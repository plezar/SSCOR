"""Shared linear transform for uint16 training patches and inference."""
from dataclasses import dataclass

import numpy as np

from .slide import Rect


@dataclass(frozen=True)
class Intensity:
    low: int
    high: int

    def __post_init__(self):
        if not 0 <= self.low < self.high <= 65535:
            raise ValueError('Acquired tissue must have a nondegenerate uint16 range')

    def encode(self, pixels):
        return (pixels.astype(np.float32) - self.low) * (2 / (self.high - self.low)) - 1

    def decode(self, values):
        return np.rint((values.astype(np.float64) + 1) * ((self.high - self.low) / 2)
                       + self.low).clip(0, 65535).astype(np.uint16)


def acquired_range(slide, mask):
    low, high = 65535, 0
    g = slide.geometry
    for y in range(0, g.height, 512):
        for x in range(0, g.width, 2048):
            rect = Rect(x, y, min(x + 2048, g.width), min(y + 512, g.height))
            active = mask.pixels(rect)
            if active.any():
                values = slide.read(rect)[active]
                low = min(low, int(values.min()))
                high = max(high, int(values.max()))
    return Intensity(low, high)
