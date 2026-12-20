from __future__ import annotations

def letterbox_geometry(original_hw: tuple[int, int], canvas_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = original_hw
    target_h, target_w = canvas_hw
    if min(height, width, target_h, target_w) <= 0:
        raise ValueError("Image and canvas dimensions must be positive")
    scale = min(target_h / height, target_w / width)
    new_h = max(1, min(target_h, int(round(height * scale))))
    new_w = max(1, min(target_w, int(round(width * scale))))
    return new_h, new_w, (target_w - new_w) // 2, (target_h - new_h) // 2

def restore_boxes(boxes, original_wh: tuple[int, int], canvas_hw: tuple[int, int]):

    width, height = original_wh
    new_h, new_w, left, top = letterbox_geometry((height, width), canvas_hw)
    restored = boxes.clone()
    restored[..., 0::2] = (restored[..., 0::2] - left) * (width / new_w)
    restored[..., 1::2] = (restored[..., 1::2] - top) * (height / new_h)
    return restored
