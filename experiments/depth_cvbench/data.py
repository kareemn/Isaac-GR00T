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

"""Dataset + collator for the CV-Bench depth probe.

Each training example is a depth-order multiple-choice question (CV-Bench format). The
collator builds Cosmos-Reason2 chat-format inputs, masks everything but the assistant answer
span for CE SFT, and produces ``depth_token_pos`` (per image-token temporal offsets) via the
tested ``gr00t.model.modules.depth_mrope.build_depth_token_pos``.
"""

import json

from gr00t.model.modules.depth_mrope import build_depth_token_pos
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


# Generic system prompt — used for both free-form VQA training (the_cauldron) and CV-Bench
# eval. For MC eval the option letter is read via the logit "The answer is (" continuation,
# so no letter-specific instruction is needed here.
SYSTEM_PROMPT = "You are a helpful visual assistant. Answer the question about the image."


def build_messages(prompt: str, image: Image.Image):
    """User turn: image + the CV-Bench prompt (question + lettered options)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def assistant_text(answer: str) -> str:
    """SFT target = the free-form answer text (e.g. "Yes.", "Pitcher.").

    Works for diverse VQA (the_cauldron) where answers are arbitrary strings. For
    multiple-choice CV-Bench the answer would just be the letter; eval doesn't rely on a
    specific target format (it forces "The answer is (" and reads A/B logits).
    """
    return answer.strip()


class DepthQADataset(Dataset):
    """Reads a jsonl of {image_path, depth_path, prompt, answer}."""

    def __init__(self, jsonl_path: str):
        with open(jsonl_path) as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = Image.open(r["image_path"]).convert("RGB")
        depth = np.load(r["depth_path"]) if r.get("depth_path") else None
        return {
            "image": image,
            "depth": depth,
            "prompt": r["prompt"],
            "answer": r["answer"],
        }


class DepthQACollator:
    """Builds batched SFT inputs with assistant-only labels and depth_token_pos.

    Args:
        processor: a Qwen3VLProcessor.
        inject_depth: if False, ``depth_token_pos`` is omitted (mode B / baseline).
        depth_scale / depth_mode / depth_min / depth_max: passed to build_depth_token_pos.
    """

    def __init__(
        self,
        processor,
        inject_depth: bool = True,
        depth_scale: float = 32.0,
        depth_mode: str = "relative",
        depth_min: float = 0.2,
        depth_max: float = 5.0,
    ):
        self.processor = processor
        # Right padding so per-sample prefix lengths index correctly into batched rows.
        self.processor.tokenizer.padding_side = "right"
        self.inject_depth = inject_depth
        self.depth_scale = depth_scale
        self.depth_mode = depth_mode
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)

    def _prefix_len(self, prompt, image):
        """Token length of the prompt (incl. expanded image tokens) up to the assistant
        generation prompt — i.e. how much of the full sequence to mask."""
        text = self.processor.apply_chat_template(
            build_messages(prompt, image), tokenize=False, add_generation_prompt=True
        )
        out = self.processor(text=[text], images=[image], return_tensors="pt", padding=False)
        return out["input_ids"].shape[1]

    def __call__(self, features):
        texts, images, depths, prefix_lens = [], [], [], []
        for f in features:
            full_text = self.processor.apply_chat_template(
                build_messages(f["prompt"], f["image"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = full_text + assistant_text(f["answer"])
            texts.append(full_text)
            images.append(f["image"])
            depths.append(f["depth"])
            prefix_lens.append(self._prefix_len(f["prompt"], f["image"]))

        batch = self.processor(text=texts, images=images, return_tensors="pt", padding=True)

        # Labels: copy input_ids, mask prompt prefix and padding with -100.
        labels = batch["input_ids"].clone()
        attn = batch["attention_mask"]
        for i, plen in enumerate(prefix_lens):
            labels[i, :plen] = -100
        labels[attn == 0] = -100
        batch["labels"] = labels

        if self.inject_depth and all(d is not None for d in depths):
            batch["depth_token_pos"] = build_depth_token_pos(
                depths,
                batch["image_grid_thw"],
                spatial_merge_size=self.merge_size,
                depth_min=self.depth_min,
                depth_max=self.depth_max,
                depth_scale=self.depth_scale,
                mode=self.depth_mode,
            )
        return batch
