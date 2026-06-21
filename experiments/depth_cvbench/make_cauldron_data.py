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

"""Build a spatial-weighted diverse VQA training mix from HuggingFaceM4/the_cauldron.

Real-image, diverse visual-reasoning data to replace v1's toy synthetic set (which caused
catastrophic forgetting). Images are embedded in the_cauldron (no separate COCO download).
Saves images to <out-dir>/images and writes train/val jsonl rows with the schema
DepthQADataset already reads: {image_path, depth_path: null, prompt, answer}. depth_path is
filled later by precompute_depth.py (DAv2).

Default recipe (~30k examples, ~60% spatial / depth-relevant):
  spatial:  vsr (front/behind/near/far), clevr (front/behind), visual7w (where)
  general:  vqav2, okvqa, cocoqa
GQA is not a the_cauldron subset; VSR+CLEVR+Visual7W cover the spatial portion.

    python -m experiments.depth_cvbench.make_cauldron_data --out-dir experiments/depth_cvbench/data_cauldron
"""

import argparse
import io
import json
import os
import random

from datasets import Image as HFImage
from datasets import Sequence, load_dataset
from PIL import Image


# (config, target (image,QA) examples, max QA pairs taken per image)
DEFAULT_RECIPE = [
    ("vsr", 6000, 3),  # spatial: in front of / behind / near / far  -> depth-relevant
    ("clevr", 6000, 2),  # spatial: explicit front/behind depth-order (rendered 3D)
    ("visual7w", 6000, 1),  # spatial: "where" + pointing
    ("vqav2", 6000, 1),  # general diversity (real COCO)
    ("aokvqa", 3000, 1),  # general + knowledge/reasoning (okvqa is path-only in cauldron)
    ("cocoqa", 3000, 1),  # general
]


def iter_subset(cfg, target, max_qa, rng):
    """Yield (PIL image, question, answer) from a cauldron subset until `target` reached.

    Loads images undecoded ({"bytes","path"}); some cauldron rows reference external FSX
    paths instead of embedding bytes — those are skipped (only byte-embedded rows are used).
    """
    ds = load_dataset("HuggingFaceM4/the_cauldron", cfg, split="train", streaming=True)
    ds = ds.cast_column("images", Sequence(HFImage(decode=False)))
    n = 0
    scanned = 0
    max_scan = target * 100  # safety: don't spin forever on a path-heavy subset
    for row in ds:
        scanned += 1
        if scanned > max_scan:
            return
        imgs = row.get("images") or []
        if len(imgs) != 1 or not imgs[0] or imgs[0].get("bytes") is None:
            continue  # skip multi-image rows and path-only (non-embedded) rows
        img = Image.open(io.BytesIO(imgs[0]["bytes"]))
        pairs = [t for t in row["texts"] if t.get("user") and t.get("assistant")]
        rng.shuffle(pairs)
        for t in pairs[:max_qa]:
            yield img, t["user"].strip(), t["assistant"].strip()
            n += 1
            if n >= target:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    rows = []
    for cfg, target, max_qa in DEFAULT_RECIPE:
        before = len(rows)
        for img, q, a in iter_subset(cfg, target, max_qa, rng):
            idx = len(rows)
            ip = os.path.join(img_dir, f"{cfg}_{idx:06d}.jpg")
            img.convert("RGB").save(ip, quality=92)
            rows.append(
                {"image_path": ip, "depth_path": None, "prompt": q, "answer": a, "source": cfg}
            )
        print(f"{cfg}: +{len(rows) - before} (total {len(rows)})", flush=True)

    rng.shuffle(rows)
    val = rows[: args.val_size]
    train = rows[args.val_size :]
    for split, items in {"val": val, "train": train}.items():
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        # per-source breakdown
        from collections import Counter

        breakdown = Counter(r["source"] for r in items)
        print(f"{split}: {len(items)} -> {path} | {dict(breakdown)}")
    print("# NOTE: run precompute_depth.py to fill depth_path before training.")


if __name__ == "__main__":
    main()
