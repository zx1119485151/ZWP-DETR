from __future__ import annotations

from typing import Any

import PIL.Image
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

from engine.core import register
from .geometry import letterbox_geometry
from engine.data._misc import BoundingBoxes, Image, Mask, Video

@register()
class Letterbox(T.Transform):

    _transformed_types = (PIL.Image.Image, Image, Video, Mask, BoundingBoxes)

    def __init__(self, size: int | tuple[int, int] = 960, fill: float = 0) -> None:
        super().__init__()
        if isinstance(size, int):
            size = (size, size)
        if len(size) != 2:
            raise ValueError("size must be an int or a (height, width) pair")
        self.size = (int(size[0]), int(size[1]))
        if self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError("size entries must be positive")
        self.fill = fill

    def _get_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        size_ref = next(i for i in flat_inputs if isinstance(i, (PIL.Image.Image, Image, Video, Mask)))
        height, width = F.get_size(size_ref)
        target_h, target_w = self.size
        new_h, new_w, left, top = letterbox_geometry((height, width), self.size)
        scale = min(target_h / height, target_w / width)
        pad_w, pad_h = target_w - new_w, target_h - new_h
        return {
            "size": [new_h, new_w],
            "padding": [left, top, pad_w - left, pad_h - top],
            "scale": scale,
        }

    def _transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        resized = self._call_kernel(
            F.resize,
            inpt,
            params["size"],
            interpolation=T.InterpolationMode.BILINEAR,
            max_size=None,
            antialias=True,
        )
        return self._call_kernel(
            F.pad,
            resized,
            padding=params["padding"],
            fill=self.fill,
            padding_mode="constant",
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size}, fill={self.fill})"
