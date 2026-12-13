from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

REPO_ID = "ibrahimhamamci/DENTEX"
REPO_TYPE = "dataset"

TRAINING_ZIP = "DENTEX/training_data.zip"
VALIDATION_ZIP = "DENTEX/validation_data.zip"
TEST_ZIP = "DENTEX/test_data.zip"
VALIDATION_TRIPLE = "DENTEX/validation_triple.json"
SUBSET_DIRS = {
    "quadrant": "training_data/quadrant",
    "enumeration": "training_data/quadrant_enumeration",
    "disease": "training_data/quadrant-enumeration-disease",
    "unlabelled": "training_data/unlabelled",
}
DEFAULT_SUBSETS: Sequence[str] = ("quadrant", "enumeration", "disease")

logger = logging.getLogger(__name__)


def _hf_filesystem():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _remote_zip_path(filename: str) -> str:
    return f"datasets/{REPO_ID}/{filename}"


def _members_for(subsets: Iterable[str]) -> List[str]:
    unknown = sorted(set(subsets) - set(SUBSET_DIRS))
    if unknown:
        raise ValueError(f"unknown subset(s) {unknown}; choose from {sorted(SUBSET_DIRS)}")
    return [SUBSET_DIRS[s] + "/" for s in subsets]


def _extract_members(
    zf: zipfile.ZipFile,
    dest: Path,
    prefixes: Sequence[str],
    overwrite: bool,
) -> int:
    written = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        if prefixes and not any(info.filename.startswith(p) for p in prefixes):
            continue
        target = dest / info.filename
        if target.exists() and not overwrite and target.stat().st_size == info.file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        written += 1
        if written % 100 == 0:
            logger.info("extracted %d files...", written)
    return written


def fetch_training_data(
    root: str | Path,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    mode: str = "stream",
    overwrite: bool = False,
) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prefixes = _members_for(subsets)

    if mode == "stream":
        logger.info("streaming %s from the Hub (subsets: %s)", TRAINING_ZIP, list(subsets))
        fs = _hf_filesystem()
        handle = fs.open(_remote_zip_path(TRAINING_ZIP), "rb")
        with zipfile.ZipFile(handle) as zf:
            n = _extract_members(zf, root, prefixes, overwrite)
    elif mode == "full":
        from huggingface_hub import hf_hub_download

        logger.info("downloading the whole %s (~10.9 GB)", TRAINING_ZIP)
        local = hf_hub_download(REPO_ID, TRAINING_ZIP, repo_type=REPO_TYPE)
        with zipfile.ZipFile(local) as zf:
            n = _extract_members(zf, root, prefixes, overwrite)
    else:
        raise ValueError(f"mode must be 'stream' or 'full', got {mode!r}")

    logger.info("wrote %d new file(s) under %s", n, root)
    return root


def fetch_validation_data(root: str | Path, overwrite: bool = False) -> Path:
    from huggingface_hub import hf_hub_download

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    zip_path = hf_hub_download(REPO_ID, VALIDATION_ZIP, repo_type=REPO_TYPE)
    with zipfile.ZipFile(zip_path) as zf:
        _extract_members(zf, root, prefixes=(), overwrite=overwrite)

    gt = hf_hub_download(REPO_ID, VALIDATION_TRIPLE, repo_type=REPO_TYPE)
    shutil.copyfile(gt, root / "validation_triple.json")
    logger.info("validation split ready under %s", root)
    return root


def fetch_test_data(root: str | Path, overwrite: bool = False) -> Path:
    from huggingface_hub import hf_hub_download

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    zip_path = hf_hub_download(REPO_ID, TEST_ZIP, repo_type=REPO_TYPE)
    with zipfile.ZipFile(zip_path) as zf:
        _extract_members(zf, root, prefixes=(), overwrite=overwrite)
    return root


def locate(root: str | Path, subset: str) -> tuple[Path, Path]:
    root = Path(root)
    if subset not in SUBSET_DIRS:
        raise ValueError(f"unknown subset {subset!r}; choose from {sorted(SUBSET_DIRS)}")
    base = root / SUBSET_DIRS[subset]
    images = base / "xrays"
    if not images.is_dir():
        raise FileNotFoundError(
            f"{images} is missing -- run fetch_training_data(root, subsets=['{subset}']) first"
        )
    jsons = sorted(base.glob("*.json"))
    if subset == "unlabelled":
        return (Path(), images)
    if not jsons:
        raise FileNotFoundError(f"no annotation json found in {base}")
    return (jsons[0], images)


def find_validation(root: str | Path) -> tuple[Path, Path]:
    root = Path(root)
    gt = root / "validation_triple.json"
    if not gt.is_file():
        raise FileNotFoundError(f"{gt} is missing -- run fetch_validation_data(root) first")
    candidates = [p for p in root.rglob("xrays") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"no xrays/ directory found under {root}")
    images = max(candidates, key=lambda p: len(p.parts))
    return gt, images


__all__ = [
    "DEFAULT_SUBSETS",
    "SUBSET_DIRS",
    "fetch_training_data",
    "fetch_validation_data",
    "fetch_test_data",
    "locate",
    "find_validation",
]
