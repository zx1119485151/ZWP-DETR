from __future__ import annotations

import torch

from engine.core import register
from engine.rtv4.postprocessor import PostProcessor
from .geometry import restore_boxes

@register()
class LetterboxPostProcessor(PostProcessor):
    __share__ = ['num_classes', 'use_focal_loss', 'num_top_queries', 'remap_mscoco_category']

    def __init__(self, num_classes=80, use_focal_loss=True, num_top_queries=300,
                 remap_mscoco_category=False, canvas_size=(960, 960)) -> None:
        super().__init__(num_classes, use_focal_loss, num_top_queries, remap_mscoco_category)
        self.canvas_size = tuple(int(v) for v in canvas_size)
        if len(self.canvas_size) != 2 or min(self.canvas_size) <= 0:
            raise ValueError('canvas_size must be positive (height, width)')
        if not use_focal_loss:
            raise ValueError('ZWP-DETR supports the configured focal-loss decoder only')

    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        if self.deploy_mode:
            raise RuntimeError('Use eager LetterboxPostProcessor for ZWP-DETR inference; export is not implemented')
        if orig_target_sizes.ndim != 2 or orig_target_sizes.shape[1] != 2:
            raise ValueError('orig_target_sizes must contain original [width, height] pairs')
        height, width = self.canvas_size
        canvas_wh = torch.tensor([width, height], device=orig_target_sizes.device,
                                 dtype=orig_target_sizes.dtype).expand_as(orig_target_sizes)
        results = super().forward(outputs, canvas_wh)
        for result, original in zip(results, orig_target_sizes):
            original_wh = tuple(int(v) for v in original.tolist())
            result['boxes'] = restore_boxes(result['boxes'], original_wh, self.canvas_size)
        return results
