"""Abnormal-tooth detection on panoramic dental x-rays (DENTEX).

Two Mask2Former models, one hierarchy:

* ``dentex.data``       -- download DENTEX, convert it to detectron2 dicts,
                           register the splits, augment x-rays safely.
* ``dentex.modeling``   -- Mask2Former with box output and auxiliary
                           quadrant / position / diagnosis heads.
* ``dentex.engine``     -- trainer, multi-stage transfer, COCO AP plus the
                           hierarchical metric DENTEX is scored on.
* ``dentex.inference``  -- run both models, bind each finding to a tooth,
                           report it and draw it.

``dentex.fdi`` holds every label mapping, so the FDI numbering is defined once.

Only ``dentex.fdi``, ``dentex.data.convert`` and ``dentex.inference.report`` /
``visualize`` are importable without detectron2; everything else needs the
detectron2 + Mask2Former stack described in the README.
"""

from . import fdi

__version__ = "0.1.0"


def locate_mask2former():
    """Put a Mask2Former checkout on ``sys.path`` if it is not importable yet.

    Mask2Former ships no installable package -- only the CUDA op under ``ops/``
    has a ``setup.py`` -- so it is used by pointing ``sys.path`` at a checkout.
    Doing that in a notebook cell only fixes *that* kernel: a subprocess started
    with ``!python scripts/train.py`` inherits none of it and dies with
    ``ModuleNotFoundError: No module named 'mask2former'``.

    Every entry point imports something from ``dentex``, so resolving the path
    here means the scripts work the same from a shell, a notebook cell and a
    subprocess, with no PYTHONPATH juggling.

    Looked at in order: ``$MASK2FORMER_DIR``, a ``Mask2Former`` directory beside
    or above the project, and ``/content/Mask2Former`` (where Colab clones land).

    Returns:
        The directory added to ``sys.path``, or ``None`` if Mask2Former was
        already importable or could not be found.
    """
    import importlib.util
    import os
    import sys
    from pathlib import Path

    try:
        if importlib.util.find_spec("mask2former") is not None:
            return None
    except (ImportError, ValueError):
        pass  # a broken parent package; fall through and try the candidates

    project_root = Path(__file__).resolve().parent.parent
    candidates = []
    env_dir = os.environ.get("MASK2FORMER_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates += [
        project_root / "Mask2Former",
        project_root.parent / "Mask2Former",
        Path("/content/Mask2Former"),
    ]

    for candidate in candidates:
        try:
            if (candidate / "mask2former" / "__init__.py").is_file():
                sys.path.insert(0, str(candidate))
                return str(candidate)
        except OSError:
            continue
    return None


_MASK2FORMER_DIR = locate_mask2former()

__all__ = ["fdi", "locate_mask2former", "__version__"]
