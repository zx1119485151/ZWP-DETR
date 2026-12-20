from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import zwp_detr.transforms
import zwp_detr.postprocessor
from engine.core import YAMLConfig
from engine.misc import dist_utils
from zwp_detr.solver import ZWPDetSolver


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--train-img', type=Path, default=None)
    parser.add_argument('--train-ann', type=Path, default=None)
    parser.add_argument('--val-img', type=Path, default=None)
    parser.add_argument('--val-ann', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--val-batch-size', type=int, default=None)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--resume', type=Path, default=None)
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()

    data = yaml.safe_load(args.config.resolve(strict=True).read_text(encoding='utf-8'))
    data = copy.deepcopy(data)
    if args.train_img is not None:
        data['train_dataloader']['dataset']['img_folder'] = str(args.train_img.resolve())
    if args.train_ann is not None:
        data['train_dataloader']['dataset']['ann_file'] = str(args.train_ann.resolve())
    if args.val_img is not None:
        data['val_dataloader']['dataset']['img_folder'] = str(args.val_img.resolve())
    if args.val_ann is not None:
        data['val_dataloader']['dataset']['ann_file'] = str(args.val_ann.resolve())
    if args.output_dir is not None:
        out = args.output_dir.resolve()
        data['output_dir'] = str(out)
        data['summary_dir'] = str(out / 'summary')
    if args.epochs is not None:
        data['epoches'] = args.epochs
    if args.batch_size is not None:
        data['train_dataloader']['total_batch_size'] = args.batch_size
    if args.val_batch_size is not None:
        data['val_dataloader']['total_batch_size'] = args.val_batch_size
    if args.workers is not None:
        data['train_dataloader']['num_workers'] = args.workers
        data['val_dataloader']['num_workers'] = args.workers
    data['seed'] = args.seed
    data['device'] = args.device
    if args.no_amp:
        data['use_amp'] = False
        if isinstance(data.get('scaler'), dict):
            data['scaler']['enabled'] = False
    if args.resume is not None:
        data['resume'] = str(args.resume.resolve(strict=True))

    out_dir = Path(data['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_path = out_dir / 'merged_config.yml'
    merged_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')

    dist_utils.setup_distributed(print_rank=0, print_method='builtin', seed=args.seed)
    set_seed(args.seed)

    with tempfile.TemporaryDirectory(prefix='zwp_train_') as tmp_dir:
        cfg_file = Path(tmp_dir) / 'run.yml'
        cfg_file.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
        cfg = YAMLConfig(str(cfg_file), resume=data.get('resume'))
        solver = ZWPDetSolver(cfg)
        solver.fit()


if __name__ == '__main__':
    main()
