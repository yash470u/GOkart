"""Decoupled product localization / region-of-interest cropping helper (Section III-C)."""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np
from PIL import Image


def crop_regions_from_image(
    image_bytes: bytes,
    boxes: Sequence[Sequence[float]] | None = None,
    normalized: bool = True,
) -> list[tuple[dict, bytes]]:
    """Extract isolated product crops from a shelf or checkout image.

    If `boxes` are omitted, returns a full-image crop plus a 2x2 grid scan
    tagged as heuristic proposals so localization remains decoupled from classification.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size

    crops: list[tuple[dict, bytes]] = []

    if boxes:
        for idx, box in enumerate(boxes):
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if normalized:
                x1, x2 = x1 * w, x2 * w
                y1, y2 = y1 * h, y2 * h
            ix1 = max(0, min(w - 1, int(round(x1))))
            iy1 = max(0, min(h - 1, int(round(y1))))
            ix2 = max(ix1 + 1, min(w, int(round(x2))))
            iy2 = max(iy1 + 1, min(h, int(round(y2))))
            crop = rgb.crop((ix1, iy1, ix2, iy2))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=95)
            crops.append(
                (
                    {"crop_idx": idx, "source": "user_roi", "box_px": [ix1, iy1, ix2, iy2]},
                    buf.getvalue(),
                )
            )
        return crops

    # Decoupled heuristic quadrant + center proposals for multi-item shelf scenes
    arr = np.asarray(rgb, dtype=np.float32)
    del arr
    proposals = [
        ("full_frame", (0, 0, w, h)),
        ("top_left", (0, 0, w // 2, h // 2)),
        ("top_right", (w // 2, 0, w, h // 2)),
        ("bottom_left", (0, h // 2, w // 2, h)),
        ("bottom_right", (w // 2, h // 2, w, h)),
    ]
    for idx, (tag, (x1, y1, x2, y2)) in enumerate(proposals):
        crop = rgb.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=92)
        crops.append(
            (
                {"crop_idx": idx, "source": f"proposal_{tag}", "box_px": [x1, y1, x2, y2]},
                buf.getvalue(),
            )
        )
    return crops
