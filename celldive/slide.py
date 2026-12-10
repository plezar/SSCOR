"""Region access and calibrated stitched-image geometry."""
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile
import zarr


@dataclass(frozen=True, order=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def slices(self):
        return np.s_[self.y0:self.y1, self.x0:self.x1]

    @property
    def area(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def intersects(self, other):
        return (self.x0 < other.x1 and other.x0 < self.x1
                and self.y0 < other.y1 and other.y0 < self.y1)

    def shift(self, dx, dy):
        return Rect(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)

    def span(self, other):
        return Rect(min(self.x0, other.x0), min(self.y0, other.y0),
                    max(self.x1, other.x1), max(self.y1, other.y1))


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    sx: float
    sy: float

    def fits(self, rect):
        return (0 <= rect.x0 < rect.x1 <= self.width
                and 0 <= rect.y0 < rect.y1 <= self.height)

    def to_um(self, rect):
        return [rect.x0 * self.sx, rect.y0 * self.sy,
                rect.x1 * self.sx, rect.y1 * self.sy]

    def box(self, values, label):
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError(f'{label} must contain four numbers')
        x0, y0, x1, y1 = [number(v, label) for v in values]
        if not (0 <= x0 < x1 <= self.width * self.sx
                and 0 <= y0 < y1 <= self.height * self.sy):
            raise ValueError(f'{label} is reversed, empty or out of bounds')
        return Rect(floor(x0 / self.sx), floor(y0 / self.sy),
                    min(self.width, ceil(x1 / self.sx)),
                    min(self.height, ceil(y1 / self.sy)))

    def line(self, value, axis, label):
        scale, size = (self.sx, self.width) if axis == 'x' else (self.sy, self.height)
        pixel = number(value, label) / scale
        if pixel < 0 or pixel >= size or floor(pixel + 0.5) >= size:
            raise ValueError(f'{label} is out of bounds after rounding')
        return floor(pixel + 0.5)


def number(value, label):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f'{label} must contain finite numbers')
    return value


class Slide:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def __enter__(self):
        self.tiff = tifffile.TiffFile(self.path)
        self.stores = {}
        try:
            self.levels = self.tiff.series[0].levels
            plane = self.levels[0]
            if plane.axes != 'YX' or plane.dtype != np.uint16:
                raise ValueError(f'{self.path} must contain a single uint16 YX plane')
            if not self.tiff.ome_metadata:
                raise ValueError(f'{self.path} is missing OME metadata')
            pixels = ElementTree.fromstring(self.tiff.ome_metadata).find('.//{*}Pixels')
            scales = []
            for axis in ('X', 'Y'):
                key = f'PhysicalSize{axis}'
                unit = pixels.get(key + 'Unit', pixels.get(f'PysicalSize{axis}Unit', 'µm'))
                factor = {'µm': 1, 'um': 1, 'nm': 0.001, 'mm': 1000}.get(unit)
                value = float(pixels.get(key, 'nan'))
                if factor is None or not isfinite(value) or value <= 0:
                    raise ValueError(f'{self.path} has invalid {key} calibration')
                scales.append(value * factor)
            self.geometry = Geometry(plane.shape[1], plane.shape[0], *scales)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        for store, _ in self.stores.values():
            store.close()
        self.tiff.close()

    def array(self, level=0):
        if level not in self.stores:
            store = self.tiff.series[0].aszarr(level=level)
            try:
                self.stores[level] = store, zarr.open(store, mode='r')
            except Exception:
                store.close()
                raise
        return self.stores[level][1]

    def read(self, rect):
        return self.array()[rect.slices]

    def overview(self, maximum=2400):
        for index, level in enumerate(self.levels):
            if max(level.shape) <= maximum:
                return self.array(index)[:]
        # Bounded output for files without a sufficiently small pyramid level.
        array = self.array(len(self.levels) - 1)
        step = ceil(max(array.shape) / maximum)
        return array[::step, ::step]
