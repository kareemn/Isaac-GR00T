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

"""Depth-aware Qwen3-VL (Cosmos-Reason2) wrapper for the CV-Bench depth probe.

Loads the *full* generative ``Qwen3VLForConditionalGeneration`` (no layer truncation,
``lm_head`` intact), injects per-patch depth into the temporal MRoPE axis by overriding the
inner model's ``get_rope_index`` (reusing the tested
``gr00t.model.modules.depth_mrope.get_rope_index_with_depth``), and applies a peft LoRA.

The single injection mechanism works for both teacher-forced SFT and ``generate()``:
``depth_token_pos`` is stashed on the inner model and consumed whenever ``get_rope_index``
runs with ``image_grid_thw`` present (the prefill). Decode steps (no image grid) fall back to
the stock behavior automatically.
"""

import logging

from gr00t.model.modules.depth_mrope import get_rope_index_with_depth
import torch
from transformers import Qwen3VLForConditionalGeneration


logger = logging.getLogger(__name__)

DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

_UNSET = object()


class _RopeShim:
    """Exposes the original (un-patched) get_rope_index so the depth helper can call it
    without recursing into the patched method."""

    def __init__(self, orig_fn, config):
        self._orig = orig_fn
        self.config = config

    def get_rope_index(self, input_ids, image_grid_thw, video_grid_thw=None, attention_mask=None):
        return self._orig(
            input_ids,
            image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )


def attach_depth_rope(cg_model: Qwen3VLForConditionalGeneration) -> None:
    """Monkeypatch the inner Qwen3VLModel.get_rope_index to fold in stored depth.

    Idempotent. After this, set ``cg_model.model._depth_token_pos`` (a 1-D long tensor of
    one offset per image token, or ``None``) before a forward/generate to apply depth.
    """
    inner = cg_model.model  # Qwen3VLModel
    if getattr(inner, "_depth_rope_attached", False):
        return

    original = inner.get_rope_index
    shim = _RopeShim(original, inner.config)
    inner._depth_token_pos = None

    def patched(input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
        # Only inject depth on the image-bearing prefill; decode steps (image_grid_thw is
        # None) use the stock path so generation positions/rope_deltas stay correct.
        depth = inner._depth_token_pos if image_grid_thw is not None else None
        if video_grid_thw is not None:
            # Depth injection is image-only for this probe; defer to stock for videos.
            return shim.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask)
        return get_rope_index_with_depth(shim, input_ids, image_grid_thw, attention_mask, depth)

    inner.get_rope_index = patched
    inner._depth_rope_attached = True


class DepthQwen3VL(Qwen3VLForConditionalGeneration):
    """Qwen3-VL that accepts a ``depth_token_pos`` kwarg (popped, not forwarded to HF)."""

    def set_depth(self, depth_token_pos):
        """Stash depth for the next forward/generate (used by the generate() path)."""
        self.model._depth_token_pos = depth_token_pos

    def forward(self, *args, depth_token_pos=_UNSET, **kwargs):
        # Only overwrite when the kwarg is explicitly passed (teacher-forced SFT and the
        # single-forward eval). When absent (generate()'s internal decode forwards), keep
        # whatever set_depth() stashed so depth still applies on the prefill.
        if depth_token_pos is not _UNSET:
            self.model._depth_token_pos = depth_token_pos
        return super().forward(*args, **kwargs)


def load_depth_vlm(
    model_name: str = "nvidia/Cosmos-Reason2-2B",
    *,
    use_lora: bool = True,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    lora_targets=None,
    lora_on_lm_head: bool = False,
    torch_dtype=torch.bfloat16,
    gradient_checkpointing: bool = True,
    attn_implementation: str = "sdpa",
):
    """Load Cosmos-Reason2 with depth-MRoPE injection and (optionally) a LoRA adapter."""
    model = DepthQwen3VL.from_pretrained(
        model_name,
        dtype=torch_dtype,
        attn_implementation=attn_implementation,
    )
    attach_depth_rope(model)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if not use_lora:
        return model

    from peft import LoraConfig, get_peft_model

    targets = list(lora_targets or DEFAULT_LORA_TARGETS)
    # lm_head lives on the CG model; q/k/v/o live in the decoder layers. peft matches by
    # suffix, so listing the names is enough.
    modules_to_save = None
    if lora_on_lm_head:
        targets = targets + ["lm_head"]

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=targets,
        modules_to_save=modules_to_save,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if gradient_checkpointing:
        # Required so activations flow grads through frozen base under checkpointing+LoRA.
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model
