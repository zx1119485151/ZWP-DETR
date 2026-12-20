from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import zwp_detr.postprocessor
from zwp_detr.geometry import letterbox_geometry
from engine.core import YAMLConfig


def preprocess(image_path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    new_h, new_w, left, top = letterbox_geometry((height, width), (960, 960))
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    image = ImageOps.expand(image, (left, top, 960 - new_w - left, 960 - new_h - top), fill=0)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0), (width, height)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/zwp_detr_m3.yml')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/ZWP_DETR_M3_best.pth')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error('--threshold must be between 0 and 1')

    data = copy.deepcopy(yaml.safe_load(args.config.resolve(strict=True).read_text(encoding='utf-8')))
    data['HGNetv2']['pretrained'] = False
    state = torch.load(args.checkpoint.resolve(strict=True), map_location='cpu', weights_only=True)
    model_state = state['ema']['module'] if isinstance(state, dict) and state.get('ema') is not None else state['model']

    with tempfile.TemporaryDirectory(prefix='zwp_infer_') as tmp_dir:
        tmp_cfg = Path(tmp_dir) / 'infer.yml'
        tmp_cfg.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
        cfg = YAMLConfig(str(tmp_cfg))
        model = cfg.model.to(args.device).eval()
        model.load_state_dict(model_state, strict=True)
        postprocessor = cfg.postprocessor

    inputs, (width, height) = preprocess(args.image)
    inputs = inputs.to(args.device)
    orig_size = torch.tensor([[width, height]], device=args.device)
    with torch.no_grad():
        output = postprocessor(model(inputs), orig_size)[0]

    labels = output['labels'].detach().cpu().numpy()
    boxes = output['boxes'].detach().cpu().numpy()
    scores = output['scores'].detach().cpu().numpy()
    selected = scores >= args.threshold

    result = {
        'image': str(args.image),
        'width': width,
        'height': height,
        'threshold': args.threshold,
        'device': args.device,
        'coordinate_space': 'original image pixels, XYXY, not clipped',
        'detections': [
            {'label': int(label), 'score': float(score), 'box_xyxy': box.tolist()}
            for label, score, box in zip(labels[selected], scores[selected], boxes[selected])
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
