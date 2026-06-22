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

"""Depth-aware MRoPE for the Qwen3-VL backbone.

Qwen3-VL uses interleaved MRoPE that partitions the per-head frequency budget
(``head_dim/2`` pairs) across three position axes: temporal (T), height (H) and
width (W). For *image* patches the temporal axis is heavily underused: within a frame
the stock ``Qwen3VLModel.get_rope_index`` gives every patch ``t_index = 0`` plus the
block base offset that H and W already carry, and T exists only to separate frames.
Since we use very few frames (often one), T only needs a small number of coarsely-spaced
values out of a large positional range, leaving spare capacity. We spend that spare range
on per-patch depth: for single-image inputs it is free; for video it is a small trade
against frame ordering. Depth lands on the temporal coordinate of image tokens only, and
the interleaving hands it a genuine multi-scale encoding (T spans the full spectrum).

This module computes depth-aware ``position_ids`` by wrapping the stock
``get_rope_index`` and adding a per-token depth offset onto the temporal row of
image tokens only. Text tokens (T=H=W=position) and the H/W rows are untouched, so
with an all-zero depth offset the result is identical to the baseline.
"""

import torch
import torch.nn.functional as F


def pool_depth_to_grid(depth_map: torch.Tensor, tokens_h: int, tokens_w: int):
    """Masked average-pool a depth map to the LLM visual-token grid.

    Args:
        depth_map: ``[H, W]`` depth in meters. Non-positive / non-finite entries are
            treated as invalid and excluded from the average.
        tokens_h, tokens_w: target grid (post patch + spatial-merge), i.e. one cell
            per LLM visual token.

    Returns:
        ``(cell_depth, valid)`` each ``[tokens_h, tokens_w]``: the per-cell mean depth
        and a boolean mask that is False where a cell had no valid pixels.
    """
    depth = depth_map.float()
    valid = torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth, torch.zeros_like(depth))

    x = depth[None, None]  # [1, 1, H, W]
    v = valid.float()[None, None]
    summed = F.adaptive_avg_pool2d(x, (tokens_h, tokens_w))
    counts = F.adaptive_avg_pool2d(v, (tokens_h, tokens_w))
    cell_valid = counts > 0
    # adaptive_avg_pool averages over all pixels; dividing by the valid fraction
    # recovers the mean over valid pixels only.
    cell_depth = torch.where(cell_valid, summed / counts.clamp_min(1e-6), torch.zeros_like(summed))
    return cell_depth[0, 0], cell_valid[0, 0]


def depth_to_offsets(
    cell_depth: torch.Tensor,
    valid: torch.Tensor,
    depth_min: float,
    depth_max: float,
    depth_scale: float,
    mode: str = "inverse",
):
    """Map per-cell depth to integer temporal-axis offsets in ``[0, depth_scale]``.

    Modes (all map *closer -> larger offset*):
      - ``"metric"``: depth in meters, clipped to ``[depth_min, depth_max]``, linear.
      - ``"inverse"``: metric depth, disparity-spaced (finer near-field). ``depth_min/max``
        are the metric clip bounds.
      - ``"relative"``: scaleless *closeness* input (e.g. Depth Anything V2 disparity, where
        larger = closer), per-image min-max normalized. ``depth_min/max`` are ignored.

    Invalid cells map to 0 (the baseline offset).
    """
    if mode == "metric":
        d = cell_depth.clamp(depth_min, depth_max)
        norm = (d - depth_min) / (depth_max - depth_min)
    elif mode == "inverse":
        d = cell_depth.clamp(depth_min, depth_max)
        inv = 1.0 / d
        inv_min, inv_max = 1.0 / depth_max, 1.0 / depth_min
        norm = (inv - inv_min) / (inv_max - inv_min)  # near -> 1, far -> 0
    elif mode == "relative":
        # Scaleless input (larger = closer); normalize over this image's valid cells.
        if valid.any():
            vals = cell_depth[valid]
            lo, hi = vals.min(), vals.max()
            norm = (cell_depth - lo) / (hi - lo + 1e-6)
        else:
            norm = torch.zeros_like(cell_depth)
    else:
        raise ValueError(
            f"Unknown depth mode {mode!r}; expected 'inverse', 'metric', or 'relative'."
        )

    offsets = torch.round(norm.clamp(0.0, 1.0) * depth_scale).long()
    offsets = offsets.masked_fill(~valid, 0)
    return offsets


def build_depth_token_pos(
    depth_maps,
    image_grid_thw: torch.Tensor,
    spatial_merge_size: int,
    depth_min: float,
    depth_max: float,
    depth_scale: float,
    mode: str = "inverse",
):
    """Build the flat per-image-token depth offset tensor for an image batch.

    Produces offsets in the exact order ``get_rope_index`` lays out image tokens:
    images in order, then temporal frames, then row-major over the (h, w) token grid.

    Args:
        depth_maps: list aligned 1:1 with ``image_grid_thw`` rows. Each entry is a
            ``[H, W]`` (single frame) or ``[T, H, W]`` depth tensor/array.
        image_grid_thw: ``[num_images, 3]`` patch grid ``(t, h, w)`` per image.
        spatial_merge_size: vision config spatial merge factor.

    Returns:
        1-D long tensor of length ``sum_i t_i * (h_i // m) * (w_i // m)``.
    """
    assert len(depth_maps) == image_grid_thw.shape[0], (
        f"got {len(depth_maps)} depth maps for {image_grid_thw.shape[0]} images"
    )
    m = spatial_merge_size
    chunks = []
    for depth_map, (t, h, w) in zip(depth_maps, image_grid_thw.tolist()):
        tokens_h, tokens_w = h // m, w // m
        dm = torch.as_tensor(depth_map).float()
        if dm.ndim == 2:
            dm = dm[None]  # [1, H, W]
        assert dm.shape[0] == t, f"depth has {dm.shape[0]} frames but grid t={t}"
        for frame in dm:
            cell_depth, valid = pool_depth_to_grid(frame, tokens_h, tokens_w)
            offsets = depth_to_offsets(cell_depth, valid, depth_min, depth_max, depth_scale, mode)
            chunks.append(offsets.flatten())  # row-major (h, then w)
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)


def get_rope_index_with_depth(
    inner_model,
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor,
    depth_token_pos: torch.Tensor | None = None,
):
    """Compute Qwen3-VL ``position_ids`` with depth folded into the temporal axis.

    Args:
        inner_model: the ``Qwen3VLModel`` (the handle the deployment path calls as
            ``inner_model.get_rope_index``), exposing ``get_rope_index`` and ``config``.
        input_ids: ``[B, L]`` token ids (image placeholders included).
        image_grid_thw: ``[num_images, 3]`` patch grid ``(t, h, w)`` per image.
        attention_mask: ``[B, L]`` attention mask.
        depth_token_pos: optional 1-D tensor of integer depth offsets, one per image
            token, ordered the same way image tokens are selected from a ``[B, L]``
            boolean mask (batch-major, then sequence/row-major within each image). Its
            length must equal the number of image tokens in ``input_ids``. ``None``
            reproduces the stock behavior exactly.

    Returns:
        ``(position_ids, rope_deltas)`` where ``position_ids`` is ``[3, B, L]``.
        ``rope_deltas`` is the stock value (depth is intentionally excluded so block
        offsets and KV-cache continuation are unaffected).
    """
    position_ids, rope_deltas = inner_model.get_rope_index(
        input_ids,
        image_grid_thw,
        video_grid_thw=None,
        attention_mask=attention_mask,
    )

    if depth_token_pos is None:
        return position_ids, rope_deltas

    image_token_id = inner_model.config.image_token_id
    img_mask = input_ids == image_token_id  # [B, L]

    num_image_tokens = int(img_mask.sum().item())
    depth_token_pos = depth_token_pos.flatten()
    if depth_token_pos.numel() != num_image_tokens:
        raise ValueError(
            f"depth_token_pos has {depth_token_pos.numel()} entries but input_ids "
            f"contains {num_image_tokens} image tokens; they must match (one depth "
            "offset per image token, batch-major then row-major within each image)."
        )

    # Add depth offset onto the temporal row (row 0) at image-token positions only.
    # `position_ids[0][img_mask]` selects image tokens in batch-major, sequence-major
    # order, which matches the row-major grid order get_rope_index used for h/w.
    depth_offset = depth_token_pos.to(device=position_ids.device, dtype=position_ids.dtype)
    position_ids[0][img_mask] = position_ids[0][img_mask] + depth_offset

    return position_ids, rope_deltas
