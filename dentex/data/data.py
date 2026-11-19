from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

from ADL_Proj_CH_MD.dentex import fdi
from ADL_Proj_CH_MD.dentex.data import download
from ADL_Proj_CH_MD.dentex.data.download import locate
from detectron2.data import DatasetCatalog, MetadataCatalog


tasks = ["quadrant", "tooth", "disease"]


DEFAULT_VAL_FRACTION = 0.1
DEFAULT_SALT = "dentex"

def _metadata_for(task: str) -> dict:
    """Metadata every DENTEX dataset carries, so downstream code can label plots."""
    return {
        "thing_classes": list(fdi.TASK_CLASS_NAMES[task]),
        "dentex_task": task,
        "dentex_num_classes": fdi.TASK_NUM_CLASSES[task],
        "quadrant_classes": list(fdi.QUADRANT_NAMES),
        "position_classes": list(fdi.POSITION_NAMES),
        "tooth_classes": list(fdi.TOOTH_CLASS_NAMES),
        "disease_classes": list(fdi.DISEASE_CLASS_NAMES),
        "evaluator_type": "dentex",
    }
def register_split(
    name: str,
    annotation_json: str | Path,
    images_dir: str | Path,
    task: str,
    split: Optional[str],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    salt: str = DEFAULT_SALT,
    extra_metadata: Optional[dict] = None,
) -> str:
    if name in DatasetCatalog:
        DatasetCatalog.remove(name)
    if name in MetadataCatalog:
        MetadataCatalog.remove(name)

    DatasetCatalog.register(
        name,
        partial(
            load_dentex,
            annotation_json=str(annotation_json),
            images_dir=str(images_dir),
            task=task,
            split=split,
            val_fraction=val_fraction,
            salt=salt,
        ),
    )
    meta = _metadata_for(task)
    meta.update(
        {
            "dentex_json": str(annotation_json),
            "image_root": str(images_dir),
            "dentex_split": split or "all",
        }
    )
    if extra_metadata:
        meta.update(extra_metadata)
    MetadataCatalog.get(name).set(**meta)
    return name

def register_dentex(
    root: str | Path,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    salt: str = DEFAULT_SALT,
    holdout_root: Optional[str | Path] = None,
    prefix: str = "dentex",
) -> Dict[str, str]:
    root = Path(root)
    tasks = list(tasks)
    registered: Dict[str, str] = {}

    for task in tasks:
        annotation_json, images_dir = locate(root, TASK_TO_SUBSET[task])
        for split in ("train", "val"):
            name = f"{prefix}_{task}_{split}"
            register_split(
                name, annotation_json, images_dir, task, split, val_fraction, salt
            )
            registered[name] = f"{task}/{split} from {annotation_json.name}"

    if holdout_root is not None:
        gt_json, images_dir = download.find_validation(holdout_root)
        name = f"{prefix}_disease_holdout"
        register_split(
            name, gt_json, images_dir, "disease", None, val_fraction, salt,
            extra_metadata={"dentex_split": "official_validation"},
        )
        registered[name] = "official DENTEX validation release (50 x-rays)"
        name = f"{prefix}_tooth_holdout_abnormal"
        register_split(
            name, gt_json, images_dir, "tooth", None, val_fraction, salt,
            extra_metadata={
                "dentex_split": "official_validation",
                "note": "only abnormal teeth are annotated; not a full tooth benchmark",
            },
        )
        registered[name] = "official validation, tooth labels (abnormal teeth only)"
    return registered
