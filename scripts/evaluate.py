from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import zwp_detr.transforms
import zwp_detr.postprocessor
from engine.core import YAMLConfig
from engine.solver.det_engine import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--img-folder', type=Path, default=None)
    parser.add_argument('--ann-file', type=Path, default=None)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()

    if args.batch < 1:
        parser.error('--batch must be positive')

    config_path = args.config.resolve(strict=True)
    checkpoint_path = args.checkpoint.resolve(strict=True)
    data = copy.deepcopy(yaml.safe_load(config_path.read_text(encoding='utf-8')))
    data.pop('__include__', None)
    data.update(output_dir=None, summary_dir=None, resume=None, tuning=None, device=args.device)
    data['HGNetv2']['pretrained'] = False

    loader = data['val_dataloader']
    if args.img_folder is not None:
        loader['dataset']['img_folder'] = str(args.img_folder.resolve(strict=True))
    else:
        loader['dataset']['img_folder'] = str((ROOT / loader['dataset']['img_folder']).resolve())
    if args.ann_file is not None:
        loader['dataset']['ann_file'] = str(args.ann_file.resolve(strict=True))
    else:
        loader['dataset']['ann_file'] = str((ROOT / loader['dataset']['ann_file']).resolve())
    loader.update(total_batch_size=args.batch, num_workers=0, persistent_workers=False)

    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    weights_key = 'ema' if isinstance(state, dict) and state.get('ema') is not None else 'model'
    model_state = state['ema']['module'] if weights_key == 'ema' else (state['model'] if isinstance(state, dict) and 'model' in state else state)

    with tempfile.TemporaryDirectory(prefix='zwp_eval_') as tmp_dir:
        tmp_cfg = Path(tmp_dir) / 'evaluation.yml'
        tmp_cfg.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
        cfg = YAMLConfig(str(tmp_cfg))
        model = cfg.model.to(args.device).eval()
        model.load_state_dict(model_state, strict=True)
        stats, _ = evaluate(
            model,
            cfg.criterion.to(args.device),
            cfg.postprocessor,
            cfg.val_dataloader,
            cfg.evaluator,
            torch.device(args.device),
        )

    print(
        json.dumps(
            {
                'config': str(config_path),
                'checkpoint': str(checkpoint_path),
                'epoch': state.get('last_epoch') if isinstance(state, dict) else None,
                'weights': weights_key,
                'metrics': stats,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
