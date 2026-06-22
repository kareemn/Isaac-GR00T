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

"""CPU tests for depth-aware MRoPE position-id construction.

These exercise the real Qwen3-VL ``get_rope_index`` logic (bound to a lightweight
config stub, no model weights) so they run under ``-m "not gpu"``.
"""

from types import SimpleNamespace

from gr00t.model.modules.depth_mrope import (
    build_depth_token_pos,
    depth_to_offsets,
    get_rope_index_with_depth,
    pool_depth_to_grid,
)
import pytest
import torch


IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
VISION_START_TOKEN_ID = 151652
SPATIAL_MERGE_SIZE = 2


class _FakeInnerModel:
    """Minimal stand-in exposing the attributes get_rope_index reads."""

    def __init__(self):
        self.config = SimpleNamespace(
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
            vision_start_token_id=VISION_START_TOKEN_ID,
            vision_config=SimpleNamespace(spatial_merge_size=SPATIAL_MERGE_SIZE),
        )

    @property
    def get_rope_index(self):
        # Bind the real implementation to this fake so we test true behavior.
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        return Qwen3VLModel.get_rope_index.__get__(self, _FakeInnerModel)


def _make_single_image_batch(grid_h=16, grid_w=16):
    """One sample: text, <vision_start>, N image tokens, text. Returns ids + grid."""
    llm_tokens = (grid_h // SPATIAL_MERGE_SIZE) * (grid_w // SPATIAL_MERGE_SIZE)
    ids = (
        [10, 11]  # leading text
        + [VISION_START_TOKEN_ID]
        + [IMAGE_TOKEN_ID] * llm_tokens
        + [12, 13, 14]  # trailing text
    )
    input_ids = torch.tensor([ids], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, image_grid_thw, attention_mask, llm_tokens


def test_zero_depth_matches_baseline():
    """All-zero depth offset must reproduce the stock position_ids exactly."""
    inner = _FakeInnerModel()
    input_ids, grid, mask, n_img = _make_single_image_batch()

    baseline, _ = get_rope_index_with_depth(inner, input_ids, grid, mask, None)
    zeroed, _ = get_rope_index_with_depth(
        inner, input_ids, grid, mask, torch.zeros(n_img, dtype=torch.long)
    )
    assert torch.equal(baseline, zeroed)


def test_depth_only_touches_temporal_row_of_image_tokens():
    """Depth lands only on row 0 (T) at image tokens, row-major; H/W/text untouched."""
    inner = _FakeInnerModel()
    input_ids, grid, mask, n_img = _make_single_image_batch()
    img_mask = input_ids == IMAGE_TOKEN_ID

    baseline, _ = get_rope_index_with_depth(inner, input_ids, grid, mask, None)
    depth = torch.arange(n_img, dtype=torch.long)
    out, _ = get_rope_index_with_depth(inner, input_ids, grid, mask, depth)

    # Row 0 at image tokens == baseline + depth, in row-major order.
    assert torch.equal(out[0][img_mask], baseline[0][img_mask] + depth)
    # Row 0 at non-image tokens unchanged.
    assert torch.equal(out[0][~img_mask], baseline[0][~img_mask])
    # Height (row 1) and width (row 2) entirely unchanged.
    assert torch.equal(out[1], baseline[1])
    assert torch.equal(out[2], baseline[2])


def test_length_mismatch_raises():
    inner = _FakeInnerModel()
    input_ids, grid, mask, n_img = _make_single_image_batch()
    with pytest.raises(ValueError):
        get_rope_index_with_depth(
            inner, input_ids, grid, mask, torch.zeros(n_img - 1, dtype=torch.long)
        )


def test_pool_depth_to_grid_masks_invalid():
    # 4x4 -> 2x2; top-left cell all zero (invalid), others constant.
    depth = torch.ones(4, 4) * 2.0
    depth[0:2, 0:2] = 0.0  # invalid quadrant
    cell, valid = pool_depth_to_grid(depth, 2, 2)
    assert not valid[0, 0]
    assert valid[0, 1] and valid[1, 0] and valid[1, 1]
    assert torch.allclose(cell[0, 1], torch.tensor(2.0))
    # Mixed cell: average over valid pixels only.
    depth2 = torch.zeros(2, 2)
    depth2[0, 0] = 4.0  # one valid pixel, rest invalid
    cell2, valid2 = pool_depth_to_grid(depth2, 1, 1)
    assert valid2[0, 0]
    assert torch.allclose(cell2[0, 0], torch.tensor(4.0))


def test_depth_to_offsets_bounds_and_monotonicity():
    cell = torch.tensor([[0.1, 1.0, 10.0]])  # near .. far (clipped to [0.2, 5.0])
    valid = torch.ones_like(cell, dtype=torch.bool)
    off = depth_to_offsets(cell, valid, 0.2, 5.0, 64, mode="inverse")
    assert off.min() >= 0 and off.max() <= 64
    # inverse mode: nearer -> larger offset
    assert off[0, 0] > off[0, 1] > off[0, 2]
    # invalid -> 0
    off_inv = depth_to_offsets(cell, torch.zeros_like(valid), 0.2, 5.0, 64)
    assert torch.equal(off_inv, torch.zeros_like(off_inv))


def test_depth_to_offsets_relative_mode():
    # Scaleless disparity-like input (larger = closer); depth_min/max ignored.
    cell = torch.tensor([[0.0, 5.0, 10.0]])  # far .. near
    valid = torch.ones_like(cell, dtype=torch.bool)
    off = depth_to_offsets(cell, valid, 0.2, 5.0, 64, mode="relative")
    # per-image min-max: farthest -> 0, nearest -> depth_scale
    assert off[0, 0].item() == 0
    assert off[0, 2].item() == 64
    assert 0 <= off[0, 1].item() <= 64
    # closer -> larger offset
    assert off[0, 2] > off[0, 1] > off[0, 0]
    # all-invalid -> zeros, no NaN
    off_bad = depth_to_offsets(cell, torch.zeros_like(valid), 0.2, 5.0, 64, mode="relative")
    assert torch.equal(off_bad, torch.zeros_like(off_bad))


def test_build_depth_token_pos_order_and_length():
    # Two images with different grids; offsets concatenated in image then row-major order.
    grid = torch.tensor([[1, 16, 16], [1, 8, 8]])
    merge = 2
    d0 = torch.full((64, 64), 1.0)
    d1 = torch.full((32, 32), 3.0)
    out = build_depth_token_pos(
        [d0, d1], grid, merge, depth_min=0.2, depth_max=5.0, depth_scale=64, mode="inverse"
    )
    n0 = (16 // merge) * (16 // merge)
    n1 = (8 // merge) * (8 // merge)
    assert out.numel() == n0 + n1
    # Constant-depth maps -> constant offset within each image.
    assert out[:n0].unique().numel() == 1
    assert out[n0:].unique().numel() == 1
    # Nearer image (d0=1.0) has a larger offset than farther (d1=3.0) in inverse mode.
    assert out[0] > out[n0]


def test_collator_builds_depth_token_pos():
    """Full collator path: depth_token_pos length matches the image-token count."""
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
    from PIL import Image

    try:
        collator = Gr00tN1d7DataCollator(
            model_name="nvidia/Cosmos-Reason2-2B", use_depth_mrope=True
        )
    except OSError as e:  # gated repo / offline CI
        pytest.skip(f"Cosmos-Reason2-2B processor unavailable: {e}")
    img = Image.fromarray((torch.rand(256, 256, 3) * 255).byte().numpy())
    depth = torch.rand(256, 256) * 3.0 + 0.5
    text = collator.processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "pick the cube"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    feature = {"vlm_content": {"text": text, "images": [img], "depth": [depth]}}

    batch = collator([feature])["inputs"]
    assert "depth_token_pos" in batch
    image_token_id = collator.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_img = int((batch["input_ids"] == image_token_id).sum())
    assert batch["depth_token_pos"].numel() == n_img


def test_depth_token_pos_feeds_rope_consistently():
    """End-to-end: offsets from build_* slot onto the temporal row via get_rope_index."""
    inner = _FakeInnerModel()
    input_ids, grid, mask, n_img = _make_single_image_batch(grid_h=16, grid_w=16)
    img_mask = input_ids == IMAGE_TOKEN_ID
    depth_map = torch.linspace(0.3, 4.0, 64 * 64).reshape(64, 64)
    depth_pos = build_depth_token_pos(
        [depth_map], grid, SPATIAL_MERGE_SIZE, 0.2, 5.0, 64, "inverse"
    )
    assert depth_pos.numel() == n_img
    baseline, _ = get_rope_index_with_depth(inner, input_ids, grid, mask, None)
    out, _ = get_rope_index_with_depth(inner, input_ids, grid, mask, depth_pos)
    assert torch.equal(out[0][img_mask], baseline[0][img_mask] + depth_pos)
