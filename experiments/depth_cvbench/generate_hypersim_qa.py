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

"""Generate CV-Bench-style depth-order QA from Hypersim, disjoint from CV-Bench.

Mirrors CV-Bench 3D "Depth" questions ("Which object is closer to the camera, the X
(red box) or the Y (blue box)?") but built from Hypersim frames NOT used by CV-Bench
(excluded via the benchmark's ``source_filename``). Ground-truth depth + instance masks give
clean labels; the rendered RGB (with drawn boxes) is the model input, and an estimated-depth
map (Depth Anything V2, precomputed separately) is the depth-MRoPE input at train time.

The generic QA logic (prompt format, box drawing, labeling, balancing) is independent of the
Hypersim I/O. ``--self-test`` exercises it on a synthetic frame without any Hypersim data.
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw


RED = (255, 0, 0)
BLUE = (0, 0, 255)


# ----------------------------------------------------------------------------------------
# Generic QA construction (Hypersim-independent, unit-testable)
# ----------------------------------------------------------------------------------------
def cvbench_prompt(name_a: str, name_b: str) -> tuple[str, str]:
    """Return (question, full_prompt) matching the CV-Bench 3D Depth template."""
    question = (
        f"Which object is closer to the camera taking this photo, the {name_a} "
        f"(highlighted by a red box) or the {name_b} (highlighted by a blue box)?"
    )
    prompt = f"{question}\nSelect from the following choices.\n(A) {name_a}\n(B) {name_b}"
    return question, prompt


def draw_boxes(image: Image.Image, bbox_a, bbox_b, width: int = 4) -> Image.Image:
    """Draw a red box around object A and a blue box around object B (xyxy)."""
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    d.rectangle(list(bbox_a), outline=RED, width=width)
    d.rectangle(list(bbox_b), outline=BLUE, width=width)
    return out


def mask_to_bbox(mask: np.ndarray):
    """xyxy bbox of a boolean mask, or None if empty."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def representative_depth(depth_m: np.ndarray, mask: np.ndarray) -> float:
    """Median GT metric depth over an instance mask (robust to outliers)."""
    vals = depth_m[mask & np.isfinite(depth_m) & (depth_m > 0)]
    return float(np.median(vals)) if vals.size else float("inf")


def make_qa_for_frame(
    instances,
    depth_m: np.ndarray,
    *,
    rng: random.Random,
    min_area: int = 1500,
    min_depth_gap: float = 0.3,
    max_pairs: int = 2,
):
    """Yield QA dicts for one frame.

    Args:
        instances: list of (class_name, boolean_mask) for distinct objects in the frame.
        depth_m: [H, W] GT metric depth (meters).
        min_area: skip masks smaller than this many pixels.
        min_depth_gap: skip pairs whose representative depths differ by less than this (m)
            — keeps labels unambiguous.
        max_pairs: cap QA per frame to limit per-scene correlation.
    """
    cands = []
    for name, mask in instances:
        if mask.sum() < min_area:
            continue
        bbox = mask_to_bbox(mask)
        if bbox is None:
            continue
        cands.append((name, bbox, representative_depth(depth_m, mask)))

    rng.shuffle(cands)
    emitted = 0
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if emitted >= max_pairs:
                return
            (na, ba, da), (nb, bb, db) = cands[i], cands[j]
            if na == nb or abs(da - db) < min_depth_gap:
                continue
            # Randomize which object is A (red) vs B (blue) for 50/50 answer balance.
            if rng.random() < 0.5:
                (na, ba, da), (nb, bb, db) = (nb, bb, db), (na, ba, da)
            _, prompt = cvbench_prompt(na, nb)
            answer = "A" if da < db else "B"  # closer = smaller metric depth
            yield {"prompt": prompt, "answer": answer, "bbox_a": ba, "bbox_b": bb}
            emitted += 1


# ----------------------------------------------------------------------------------------
# CV-Bench exclusion
# ----------------------------------------------------------------------------------------
def load_cvbench_source_filenames() -> set:
    """Filenames CV-Bench drew its Hypersim frames from (to keep train disjoint)."""
    from datasets import load_dataset

    ds = load_dataset("nyu-visionx/CV-Bench", "3D", split="test")
    keys = set()
    for r in ds:
        for k in ("source_filename", "filename"):
            if r.get(k):
                keys.add(os.path.basename(str(r[k])))
    return keys


# ----------------------------------------------------------------------------------------
# Hypersim adapter — DOCUMENTED ASSUMPTIONS; verify against your Hypersim copy.
# Standard layout per scene (e.g. ai_001_001):
#   images/scene_cam_XX_final_preview/frame.NNNN.color.jpg      (RGB)
#   images/scene_cam_XX_geometry_hdf5/frame.NNNN.depth_meters.hdf5
#   images/scene_cam_XX_geometry_hdf5/frame.NNNN.semantic_instance.hdf5
#   images/scene_cam_XX_geometry_hdf5/frame.NNNN.semantic.hdf5  (NYU40 class ids)
# ----------------------------------------------------------------------------------------
NYU40 = {
    1: "wall",
    2: "floor",
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    13: "blinds",
    14: "desk",
    15: "shelves",
    16: "curtain",
    17: "dresser",
    18: "pillow",
    19: "mirror",
    20: "floormat",
    21: "clothes",
    22: "ceiling",
    23: "books",
    24: "refrigerator",
    25: "television",
    26: "paper",
    27: "towel",
    28: "shower curtain",
    29: "box",
    30: "whiteboard",
    31: "person",
    32: "nightstand",
    33: "toilet",
    34: "sink",
    35: "lamp",
    36: "bathtub",
    37: "bag",
    38: "otherstructure",
    39: "otherfurniture",
    40: "otherprop",
}
# Structural/background classes excluded from QA objects.
SKIP_CLASSES = {"wall", "floor", "ceiling", "window", "door", "otherstructure"}


def iter_hypersim_frames(root: str):
    """Yield (frame_id, rgb PIL, depth_m np, instances list[(name, mask)]).

    Implemented against the standard Hypersim layout above. Adjust paths if your copy
    differs. Requires h5py.
    """
    import glob

    import h5py

    color_paths = sorted(glob.glob(os.path.join(root, "**", "*.color.jpg"), recursive=True))
    for cp in color_paths:
        geo = cp.replace("_final_preview", "_geometry_hdf5")
        depth_p = geo.replace(".color.jpg", ".depth_meters.hdf5")
        inst_p = geo.replace(".color.jpg", ".semantic_instance.hdf5")
        sem_p = geo.replace(".color.jpg", ".semantic.hdf5")
        if not (os.path.exists(depth_p) and os.path.exists(inst_p) and os.path.exists(sem_p)):
            continue

        with h5py.File(depth_p, "r") as h:
            depth_m = np.asarray(h["dataset"]).astype(np.float32)
        with h5py.File(inst_p, "r") as h:
            inst = np.asarray(h["dataset"])
        with h5py.File(sem_p, "r") as h:
            sem = np.asarray(h["dataset"])

        instances = []
        for iid in np.unique(inst):
            if iid <= 0:
                continue
            mask = inst == iid
            classes, counts = np.unique(sem[mask], return_counts=True)
            cls_id = int(classes[counts.argmax()])
            name = NYU40.get(cls_id)
            if name is None or name in SKIP_CLASSES:
                continue
            instances.append((name, mask))

        yield os.path.relpath(cp, root), Image.open(cp).convert("RGB"), depth_m, instances


# ----------------------------------------------------------------------------------------
def _self_test(out_dir):
    """Synthetic frame: two boxes at different depths; checks labeling + rendering."""
    rng = random.Random(0)
    H, W = 200, 300
    depth = np.full((H, W), 5.0, np.float32)
    m1 = np.zeros((H, W), bool)
    m1[20:90, 20:120] = True
    depth[m1] = 1.0  # near
    m2 = np.zeros((H, W), bool)
    m2[100:170, 160:260] = True
    depth[m2] = 3.0  # far
    qas = list(make_qa_for_frame([("chair", m1), ("table", m2)], depth, rng=rng))
    assert qas, "expected at least one QA"
    # The near object (chair, depth 1.0) must be labeled closer regardless of A/B order.
    for qa in qas:
        a_name = qa["prompt"].split("(A) ")[1].split("\n")[0]
        expected = "A" if a_name == "chair" else "B"
        assert qa["answer"] == expected, (qa, a_name)
    img = Image.fromarray(np.full((H, W, 3), 128, np.uint8))
    boxed = draw_boxes(img, qas[0]["bbox_a"], qas[0]["bbox_b"])
    os.makedirs(out_dir, exist_ok=True)
    boxed.save(os.path.join(out_dir, "selftest.png"))
    print("self-test OK:", qas[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypersim-root", help="Root of the Hypersim download")
    ap.add_argument("--out-dir", required=True, help="Where boxed images + jsonl are written")
    ap.add_argument("--max-examples", type=int, default=12000)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test(args.out_dir)
        return

    assert args.hypersim_root, "--hypersim-root required unless --self-test"
    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    excluded = load_cvbench_source_filenames()
    print(f"# excluding {len(excluded)} CV-Bench source frames")

    rows, n = [], 0
    for frame_id, rgb, depth_m, instances in iter_hypersim_frames(args.hypersim_root):
        if os.path.basename(frame_id) in excluded:
            continue
        for qa in make_qa_for_frame(instances, depth_m, rng=rng):
            boxed = draw_boxes(rgb, qa["bbox_a"], qa["bbox_b"])
            stem = f"{n:07d}"
            img_path = os.path.join(img_dir, f"{stem}.png")
            boxed.save(img_path)
            rows.append(
                {
                    "image_path": img_path,
                    "depth_path": None,
                    "prompt": qa["prompt"],
                    "answer": qa["answer"],
                }
            )
            n += 1
            if n >= args.max_examples:
                break
        if n >= args.max_examples:
            break

    rng.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    splits = {"val": rows[:n_val], "train": rows[n_val:]}
    for split, items in splits.items():
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        n_a = sum(1 for r in items if r["answer"] == "A")
        print(f"# {split}: {len(items)} examples ({n_a} A / {len(items) - n_a} B) -> {path}")
    print("# NOTE: run precompute_depth.py to fill depth_path before training.")


if __name__ == "__main__":
    main()
