from __future__ import annotations

import copy
import itertools
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set


import torch

from detectron2.data.build import get_detection_dataset_dicts
from detectron2.data.samplers import RepeatFactorTrainingSampler

from detectron2.config import CfgNode
from detectron2.data import MetadataCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.engine import DefaultTrainer
from detectron2.solver.build import maybe_add_gradient_clipping

from ..data.mapper import DentexDatasetMapper
from .evaluator import build_evaluator

logger = logging.getLogger(__name__)

class DentexTrainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        mapper = DentexDatasetMapper.from_config(cfg, is_train=True)
        threshold = cfg.DATALOADER.REPEAT_THRESHOLD_DENTEX
        if threshold <= 0 :
            return build_detection_train_loader(cfg, mapper=mapper)
        dataset = get_detection_dataset_dicts(
            cfg.DATASETS.TRAIN,
            filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
            min_keypoints=0,
            proposal_files=None,
        )
        repeat_factors = RepeatFactorTrainingSampler.repeat_factors_from_category_frequency(
            dataset, threshold)
        sampler = RepeatFactorTrainingSampler(repeat_factors)
        return build_detection_train_loader(
                    dataset=dataset,
                    mapper=mapper,
                    sampler=sampler,
                    total_batch_size=cfg.SOLVER.IMS_PER_BATCH,
                    num_workers=cfg.DATALOADER.NUM_WORKERS,
                )

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
        return build_evaluator(cfg, dataset_name, output_folder)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        mapper = DentexDatasetMapper.from_config(cfg, is_train=False)
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)


    @classmethod
    def build_lr_scheduler(cls, cfg: CfgNode, optimizer):
        from detectron2.solver import build_lr_scheduler

        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg: CfgNode, model: torch.nn.Module):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {"lr": cfg.SOLVER.BASE_LR, "weight_decay": cfg.SOLVER.WEIGHT_DECAY}

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        seen: Set[torch.nn.Parameter] = set()
        for module_name, module in model.named_modules():
            for param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad or value in seen:
                    continue
                seen.add(value)

                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                if (
                    "relative_position_bias_table" in param_name
                    or "absolute_pos_embed" in param_name
                ):
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})


        def maybe_full_model_clipping(optimizer_class):
            clip_value = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enabled = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_value > 0.0
            )
            if not enabled:
                return optimizer_class

            class FullModelGradientClippingOptimizer(optimizer_class):
                def step(self, closure=None):
                    all_params = itertools.chain(
                        *[group["params"] for group in self.param_groups]
                    )
                    torch.nn.utils.clip_grad_norm_(all_params, clip_value)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_full_model_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_full_model_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"unsupported SOLVER.OPTIMIZER {optimizer_type!r}")

        if cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE != "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer


def _read_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        with open(path, "rb") as handle:
            blob = pickle.load(handle, encoding="latin1")
    else:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("model", blob) if isinstance(blob, dict) else blob
    return {k: torch.as_tensor(v) for k, v in state.items()}

def inspect_transfer(model: torch.nn.Module, checkpoint_path: str):
    source = _read_state_dict(checkpoint_path)
    target = model.state_dict()

    report: Dict[str, List[str]] = {
        "matched": [],
        "shape_mismatch": [],
        "missing_in_checkpoint": [],
        "unused_in_checkpoint": [],
    }
    for key, tensor in target.items():
        if key not in source:
            report["missing_in_checkpoint"].append(key)
        elif tuple(source[key].shape) != tuple(tensor.shape):
            report["shape_mismatch"].append(
                f"{key}: checkpoint {tuple(source[key].shape)} vs model {tuple(tensor.shape)}"
            )
        else:
            report["matched"].append(key)
    report["unused_in_checkpoint"] = [k for k in source if k not in target]

    return report


def filter_checkpoint(
    checkpoint_path: str,
    output_path: str,
    drop_substrings: Sequence[str] = ("class_embed", "static_query", "query_feat"),
):
    path = Path(checkpoint_path)
    if path.suffix == ".pkl":
        with open(path, "rb") as handle:
            blob = pickle.load(handle, encoding="latin1")
        model_state = blob["model"]
        kept = {k: v for k, v in model_state.items() if not any(s in k for s in drop_substrings)}
        blob["model"] = kept
        with open(output_path, "wb") as handle:
            pickle.dump(blob, handle)
    else:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model_state = blob.get("model", blob)
        kept = {k: v for k, v in model_state.items() if not any(s in k for s in drop_substrings)}
        # tensors only: torch >= 2.6 refuses numpy arrays when detectron2 reads it back
        kept = {k: torch.as_tensor(v) for k, v in kept.items()}
        if "model" in blob:
            blob["model"] = kept
        else:
            blob = kept
        torch.save(blob, output_path)

    removed = len(model_state) - len(kept)
    logger.info("filtered %s -> %s (%d tensors removed)", checkpoint_path, output_path, removed)
    return output_path


__all__ = ["DentexTrainer", "filter_checkpoint", "inspect_transfer"]
