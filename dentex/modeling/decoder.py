from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from detectron2.config import configurable

from .hierarchy import LevelSpec, resolve_levels

from mask2former.modeling.transformer_decoder.mask2former_transformer_decoder import (  # noqa: E402,E501
    MultiScaleMaskedTransformerDecoder,
)
from mask2former.modeling.transformer_decoder.maskformer_transformer_decoder import (  # noqa: E402,E501
    TRANSFORMER_DECODER_REGISTRY,
)


@TRANSFORMER_DECODER_REGISTRY.register()
class HierarchicalMultiScaleMaskedTransformerDecoder(MultiScaleMaskedTransformerDecoder):

    @configurable
    def __init__(
        self,
        in_channels,
        mask_classification,
        *,
        aux_levels,
        **kwargs
    ):
        super().__init__(in_channels, mask_classification, **kwargs)
        self.aux_levels = list(resolve_levels(aux_levels))
        hidden_dim = kwargs["hidden_dim"]
        self.aux_class_embed = nn.ModuleDict(
            {
                level.name: nn.Linear(hidden_dim, level.num_classes + 1)
                                for level in self.aux_levels
            }
        )
        self._aux_buffer = []

    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = super().from_config(cfg, in_channels, mask_classification)
        ret["aux_levels"] = list(cfg.MODEL.DENTEX.AUX_HEADS)
        return ret

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        outputs_class, outputs_mask, attn_mask = super().forward_prediction_heads(
                    output, mask_features, attn_mask_target_size
                )
        if self.aux_levels:
            decoder_output = self.decoder_norm(output).transpose(0,1)
            self._aux_buffer.append(
                {
                    level.name: self.aux_class_embed[level.name](decoder_output)
                    for level in self.aux_levels
                }
            )
        return outputs_class, outputs_mask, attn_mask

    def forward(self, x, mask_features, mask):
        self._aux_buffer = []
        out = super().forward(x, mask_features, mask)

        if not self.aux_levels:
            return out

        buffer, self._aux_buffer = self._aux_buffer, []
        aux_outputs = out.get("aux_outputs") or []
        expected = len(aux_outputs) +1
        if len(buffer) != expected:
            raise RuntimeError(
                            f"collected {len(buffer)} auxiliary prediction(s) but the decoder "
                            f"produced {expected} layer output(s); the upstream Mask2Former "
                            "decoder loop may have changed"
                        )

        for level in self.aux_levels:
            out[level.logits_key] = buffer[-1][level.name]
        for i, aux in enumerate(aux_outputs):
            for level in self.aux_levels:
                aux[level.logits_key] = buffer[i][level.name]
        return out

__all__ = ["HierarchicalMultiScaleMaskedTransformerDecoder"]