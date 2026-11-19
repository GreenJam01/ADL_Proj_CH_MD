from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from ADL_Proj_CH_MD.dentex.data.data import register_dentex
from dentex.config import setup_cfg

STAGE_TRANSFER_DROP = ("class_embed", "aux_class_embed")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="dataset/dentex")
    parser.add_argument("--holdout-root", default="dataset/dentex_val")
    parser.add_argument(
        "--init-from",
        default="",
        help="checkpoint from a previous stage; its class heads are stripped",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--dist-url", default="auto")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the config, datasets and model, then exit without training",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="KEY value config overrides")
    args = parser.parse_args(argv)
    args.config_file = args.config
    return args

def build(args):
    cfg = setup_cfg(args.config, args.opts, freeze = False)
    cfg.DATASETS.DENTEX_ROOT = args.data_root
    cfg.DATASETS.DENTEX_HOLDOUT_ROOT = args.holdout_root
    register_dentex(root = cfg.DATASETS.DENTEX_ROOT,
                    val_fraction=cfg.DATASETS.DENTEX_VAL_FRACTION,
                    salt=cfg.DATASETS.DENTEX_SPLIT_SALT,
                    holdout_root=cfg.DATASETS.DENTEX_HOLDOUT_ROOT or None)
    if args.init_from:
            from dentex.engine.trainer import filter_checkpoint
    
            stripped = Path(cfg.OUTPUT_DIR) / "init_from_previous_stage.pth"
            stripped.parent.mkdir(parents=True, exist_ok=True)
            filter_checkpoint(args.init_from, str(stripped), drop_substrings=STAGE_TRANSFER_DROP)
            cfg.MODEL.WEIGHTS = str(stripped)
    
    cfg.freeze()
    return cfg
    
def main_worker(args):
    from detectron2.engine import default_setup, launch  
    from detectron2.utils import comm

    from dentex.engine.trainer import DentexTrainer, inspect_transfer

    cfg = build(args)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    default_setup(cfg, args)

    

    if args.eval_only:
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.modeling import build_model

        model = build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        results = DentexTrainer.test(cfg, model)
        if comm.is_main_process():
            print(results)
        return results

    trainer = DentexTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from detectron2.engine import launch

    launch(
        main_worker,
        args.num_gpus,
        num_machines=1,
        machine_rank=0,
        dist_url=args.dist_url,
        args=(args,),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
    