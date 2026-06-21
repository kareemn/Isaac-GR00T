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

"""Generate synthetic depth-order QA (CV-Bench format) with clean GT depth.

A "domain-transfer warmup" set: cheap toy scenes where the *only* reliable cue to which
object is closer is the depth-RoPE channel (flat objects carry no perspective cue), forcing
the model to learn to read depth. Each example saves the RGB (with red/blue boxes) and a
clean GT disparity map (1/depth, larger = closer) for the depth-MRoPE input.

Reuses the CV-Bench prompt/label/box helpers from generate_hypersim_qa.py.

    python -m experiments.depth_cvbench.make_synthetic_data --out-dir data_syn --n 3000
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image

from experiments.depth_cvbench.generate_hypersim_qa import draw_boxes, make_qa_for_frame


OBJECTS = [
    "chair",
    "table",
    "lamp",
    "box",
    "sofa",
    "bookshelf",
    "plant",
    "stool",
    "cabinet",
    "tv",
    "vase",
    "clock",
    "basket",
    "monitor",
    "fan",
    "bottle",
]


def _rand_rect(rng, W, H, region):
    """Random rect (x0,y0,x1,y1) within a horizontal region (xa,xb fractions of W)."""
    xa, xb = region
    x0 = rng.randint(int(W * xa) + 5, int(W * xb) - 70)
    y0 = rng.randint(15, H - 100)
    w = rng.randint(55, 85)
    h = rng.randint(55, 95)
    return (x0, y0, min(x0 + w, int(W * xb) - 2), min(y0 + h, H - 5))


def make_example(rng, nrng, W=256, H=256):
    """Return (PIL image with boxes, GT disparity map, qa dict) or None."""
    # Varied background: random base color + light noise.
    base = np.array([rng.randint(60, 200) for _ in range(3)], np.uint8)
    img = np.tile(base, (H, W, 1)).astype(np.int16)
    img += nrng.integers(-15, 16, size=(H, W, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)

    depth_m = np.full((H, W), rng.uniform(6.0, 10.0), np.float32)  # far background

    def paint(rect, color, depth):
        x0, y0, x1, y1 = rect
        img[y0:y1, x0:x1] = color
        m = np.zeros((H, W), bool)
        m[y0:y1, x0:x1] = True
        depth_m[m] = depth
        return m

    # Two target objects on opposite halves; depths random & well-separated.
    ra = _rand_rect(rng, W, H, (0.0, 0.5))
    rb = _rand_rect(rng, W, H, (0.5, 1.0))
    da = rng.uniform(0.5, 2.0)
    db = rng.uniform(2.5, 6.0)
    if rng.random() < 0.5:
        da, db = db, da
    na, nb = rng.sample(OBJECTS, 2)
    ma = paint(ra, [rng.randint(0, 255) for _ in range(3)], da)
    mb = paint(rb, [rng.randint(0, 255) for _ in range(3)], db)

    # 0-2 distractor objects (drawn + given depth, but not asked about).
    for _ in range(rng.randint(0, 2)):
        rd = _rand_rect(rng, W, H, (0.0, 1.0))
        paint(rd, [rng.randint(0, 255) for _ in range(3)], rng.uniform(0.5, 8.0))

    qas = list(make_qa_for_frame([(na, ma), (nb, mb)], depth_m, rng=rng))
    if not qas:
        return None
    qa = qas[0]
    boxed = draw_boxes(Image.fromarray(img), qa["bbox_a"], qa["bbox_b"])
    disparity = (1.0 / depth_m).astype(np.float32)  # clean GT, larger = closer
    return boxed, disparity, qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    dep_dir = os.path.join(args.out_dir, "depths")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(dep_dir, exist_ok=True)

    rows = []
    i = 0
    while len(rows) < args.n:
        out = make_example(rng, nrng)
        i += 1
        if out is None:
            continue
        boxed, disparity, qa = out
        stem = f"{len(rows):06d}"
        ip = os.path.join(img_dir, f"{stem}.png")
        dp = os.path.join(dep_dir, f"{stem}.npy")
        boxed.save(ip)
        np.save(dp, disparity)
        rows.append(
            {"image_path": ip, "depth_path": dp, "prompt": qa["prompt"], "answer": qa["answer"]}
        )

    rng.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    for split, items in {"val": rows[:n_val], "train": rows[n_val:]}.items():
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        n_a = sum(1 for r in items if r["answer"] == "A")
        print(f"{split}: {len(items)} ({n_a} A / {len(items) - n_a} B) -> {path}")


if __name__ == "__main__":
    main()
