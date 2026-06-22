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

"""Blend a depth-bottlenecked spike into a diverse base mix (the v3 recipe).

v2 showed diverse real-image training fixes forgetting but the model *ignores* the depth
channel — on real images depth is recoverable from RGB, so depth is never required. The fix:
add a minority of synthetic depth-order examples where depth is the *only* cue (flat boxes,
injected GT depth). The spike forces the depth circuit to form; the diverse base majority
keeps general ability (no forgetting).

Both inputs are jsonl with the schema DepthQADataset reads ({image_path, depth_path, prompt,
answer}); all referenced images/depths must already exist on disk. The base provides
diversity, the spike provides depth bottlenecking.

    python -m experiments.depth_cvbench.make_mixed_data \
        --base-jsonl  experiments/depth_cvbench/data_cauldron/train.jsonl \
        --spike-jsonl experiments/depth_cvbench/data_syn12k/train.jsonl --spike-n 8000 \
        --out experiments/depth_cvbench/data_v3/train.jsonl
"""

import argparse
from collections import Counter
import json
import os
import random


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-jsonl", required=True, help="diverse base mix (e.g. cauldron)")
    ap.add_argument("--spike-jsonl", required=True, help="depth-bottlenecked spike (synthetic)")
    ap.add_argument("--spike-n", type=int, default=8000)
    ap.add_argument("--spike-source", default="synthetic_depthorder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base = load(args.base_jsonl)
    spike = load(args.spike_jsonl)
    assert all(r.get("depth_path") for r in spike[:5]), "spike rows must carry depth_path"
    rng.shuffle(spike)
    spike = spike[: args.spike_n]
    for r in spike:
        r["source"] = args.spike_source

    mix = base + spike
    rng.shuffle(mix)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in mix:
            f.write(json.dumps(r) + "\n")

    src = Counter(r.get("source", "?") for r in mix)
    print(f"wrote {len(mix)} -> {args.out}")
    print(f"spike fraction: {100 * len(spike) / len(mix):.1f}%  | sources: {dict(src)}")


if __name__ == "__main__":
    main()
