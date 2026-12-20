from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def preprocess(image_path: Path) -> tuple[np.ndarray, tuple[int, int, int, int, int, int]]:
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    scale = min(960 / height, 960 / width)
    new_h = max(1, min(960, int(round(height * scale))))
    new_w = max(1, min(960, int(round(width * scale))))
    left, top = (960 - new_w) // 2, (960 - new_h) // 2
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    image = ImageOps.expand(image, (left, top, 960 - new_w - left, 960 - new_h - top), fill=0)
    tensor = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy()[None] / 255.0
    return tensor, (width, height, new_w, new_h, left, top)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=ROOT / 'weights/ZWP_DETR_M3_960.onnx')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument(
        '--provider',
        choices=['CPUExecutionProvider', 'CUDAExecutionProvider', 'TensorrtExecutionProvider'],
        default='CPUExecutionProvider',
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error('--threshold must be between 0 and 1')
    if args.provider not in ort.get_available_providers():
        parser.error(f'{args.provider} is unavailable. Installed providers: {ort.get_available_providers()}')

    providers = [args.provider] if args.provider == 'CPUExecutionProvider' else [args.provider, 'CPUExecutionProvider']
    session = ort.InferenceSession(str(args.model), providers=providers)
    inputs, geometry = preprocess(args.image)
    labels, boxes, scores = session.run(['labels', 'boxes', 'scores'], {'images': inputs})
    width, height, new_w, new_h, left, top = geometry
    selected = scores[0] >= args.threshold
    restored = boxes[0, selected].copy()
    restored[:, 0::2] = (restored[:, 0::2] - left) * (width / new_w)
    restored[:, 1::2] = (restored[:, 1::2] - top) * (height / new_h)

    result = {
        'image': str(args.image),
        'width': width,
        'height': height,
        'threshold': args.threshold,
        'session_providers': session.get_providers(),
        'coordinate_space': 'original image pixels, XYXY, not clipped',
        'detections': [
            {'label': int(label), 'score': float(score), 'box_xyxy': box.tolist()}
            for label, score, box in zip(labels[0, selected], scores[0, selected], restored)
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
