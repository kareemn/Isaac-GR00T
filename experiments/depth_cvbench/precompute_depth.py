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

"""Precompute Depth Anything V2 depth for a set of images and cache them as .npy.

DAv2 outputs scaleless *relative* depth (disparity-like, larger = closer), which is the
expected input for ``depth_mode="relative"`` in the depth-MRoPE pipeline.

Usage:
    python -m experiments.depth_cvbench.precompute_depth \
        --images-jsonl train_qa.jsonl --image-key image_path --out-dir depths/

The jsonl rows must contain an image path under ``--image-key``; one ``<stem>.npy`` is
written per image into ``--out-dir`` and the resolved depth path is printed.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image
import torch


DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"


def load_estimator(model_name: str, device: str):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device).eval()
    return processor, model


@torch.no_grad()
def estimate_depth(processor, model, image: Image.Image, device: str) -> np.ndarray:
    """Return a float32 [H, W] relative-depth map at the image's native resolution."""
    inputs = processor(images=image, return_tensors="pt").to(device)
    pred = model(**inputs).predicted_depth  # [1, h, w]
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=image.size[::-1], mode="bilinear", align_corners=False
    )
    return pred.squeeze().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-jsonl", required=True)
    ap.add_argument("--image-key", default="image_path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--update-jsonl", action="store_true",
                    help="Rewrite the input jsonl with depth_path filled for every row")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    processor, model = load_estimator(args.model, args.device)

    with open(args.images_jsonl) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    seen = {}
    for i, r in enumerate(rows):
        img_path = r[args.image_key]
        if img_path not in seen:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(args.out_dir, f"{stem}.npy")
            if args.overwrite or not os.path.exists(out_path):
                depth = estimate_depth(
                    processor, model, Image.open(img_path).convert("RGB"), args.device
                )
                np.save(out_path, depth.astype(np.float16))  # fp16: depth is min-max normalized
            seen[img_path] = out_path
        if args.update_jsonl:
            r["depth_path"] = seen[img_path]
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(rows)} ({len(seen)} unique)", flush=True)

    if args.update_jsonl:
        with open(args.images_jsonl, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    print(f"# wrote {len(seen)} depth maps to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
