from __future__ import annotations

import logging
from typing import Dict, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from mask2former.modeling.criterion import SetCriterion

from .hierarchy import LevelSpec, resolve_levels

logger = logging.getLogger(__name__)

IGNORE_INDEX = -1

def inverse_frequency_weights(counts, power=0.5, normalise=True):
    counts_t = torch.as_tensor(counts, dtype=torch.float32).clamp(min=1.0)
    weights = counts_t.pow(-float(power))
    if normalise:
        weights = weights/weights.mean()
    return weights

class HierarchicalSetCriterion(SetCriterion):
    def __init__(
            self,
            num_classes,
            matcher,
            weight_dict,
            eos_coef,
            losses,
            num_points,
            oversample_ratio,
            importance_sample_ratio,
            aux_levels,
            aux_eos_coef,
            class_weights,
            primary_level
    ):
        super().__init__(
            num_classes,
            matcher,
            weight_dict,
            eos_coef,
            list(losses),
            num_points,
            oversample_ratio,
            importance_sample_ratio,
        )
        self.aux_levels = list(resolve_levels(aux_levels))
        aux_eos_coef = eos_coef if aux_eos_coef is None else aux_eos_coef

        class_weights = dict(class_weights or {})

        primary_weights = class_weights.get(primary_level) if primary_level else None
        if primary_weights is not None:
            primary_weights = torch.as_tensor(primary_weights, dtype=torch.float32)
            if primary_weights.numel() != num_classes:
                raise ValueError(
                    f"class_weights[{primary_level!r}] must have {num_classes} "
                                        f"entries to weight the primary head, got {primary_weights.numel()}"
                )
            empty_weight = self.empty_weight.clone()
            empty_weight[:num_classes] = primary_weights
            self.empty_weight.copy_(empty_weight)
        for level in self.aux_levels:
            weights = torch.ones(level.num_classes+1)
            override = class_weights.get(level.name)
            if override is not None:
                override = torch.as_tensor(override, dtype=torch.float32)
                if override.numel() != level.num_classes:
                    raise ValueError(
                                            f"class_weights[{level.name!r}] must have "
                                            f"{level.num_classes} entries, got {override.numel()}"
                                        )
                weights[: level.num_classes] = override
            weights[-1] = aux_eos_coef
            self.register_buffer(f"empty_weight_{level.name}", weights)
    def _empty_weight(self, level: LevelSpec):
        return getattr(self, f"empty_weight_{level.name}")

    def loss_hierarchy(self, outputs, targets, indices, num_masks):
        losses: Dict[str, torch.Tensor] = {}
        if not self.aux_levels:
            return losses
        idx = self._get_src_permutation_idx(indices)
        for level in self.aux_levels:
                    logits = outputs.get(level.logits_key)
                    if logits is None:
                        raise KeyError(
                            f"the decoder did not emit {level.logits_key!r}; is "
                            f"MODEL.MASK_FORMER.TRANSFORMER_DECODER_NAME set to the "
                            f"hierarchical decoder and {level.name!r} listed in "
                            f"MODEL.DENTEX.AUX_HEADS?"
                        )
                    logits = logits.float()
                    target = torch.full(
                        logits.shape[:2],
                        level.num_classes, 
                        dtype=torch.int64,
                        device=logits.device,
                    )
                    matched = torch.cat(
                        [t[level.target_key][j] for t, (_, j) in zip(targets, indices)]
                    ) if len(idx[0]) else torch.zeros(0, dtype=torch.int64, device=logits.device)
                    if len(idx[0]):
                        target[idx] = matched.to(target.dtype)
        
                    losses[level.loss_key] = F.cross_entropy(
                        logits.transpose(1, 2),
                        target,
                        self._empty_weight(level),
                        ignore_index=IGNORE_INDEX,
                    )
        return losses

    def get_loss(self, loss, outputs, targets, indices, num_masks):
         if loss == "hierarchy":
              return self.loss_hierarchy(outputs, targets, indices, num_masks)
         return super().get_loss(loss, outputs, targets, indices, num_masks)

def build_hierarchical_weight_dict(
    base: Mapping[str, float],
    aux_levels: Iterable[str],
    aux_weights: Mapping[str, float],
    dec_layers: int,
    deep_supervision: bool,
) -> Dict[str, float]:
    # MaskFormer.forward drops every loss whose key is not in weight_dict, so the
    # names must match LevelSpec.loss_key ("loss_quadrant"), and each decoder
    # layer needs its own copy of every loss ("loss_ce_0", "loss_quadrant_0", ...).
    weight_dict = dict(base)
    for level in aux_levels:
        weight_dict[f"loss_{level}"] = float(aux_weights.get(level, 1.0))
    if deep_supervision:
        extra: Dict[str, float] = {}
        for i in range(dec_layers - 1):
            extra.update({f"{key}_{i}": value for key, value in weight_dict.items()})
        weight_dict.update(extra)
    return weight_dict


__all__ = [
    "HierarchicalSetCriterion",
    "IGNORE_INDEX",
    "build_hierarchical_weight_dict",
    "inverse_frequency_weights",
]
