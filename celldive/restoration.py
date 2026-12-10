"""Bounded overlap blending and pyramidal OME-TIFF export."""
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from .sampling import positions
from .slide import Rect, Slide


logger = logging.getLogger(__name__)


def blend(slide, skip, intensity, predict, output, window=256, stride=128, batch_size=8):
    g = slide.geometry
    if not 0 < stride <= window or batch_size < 1:
        raise ValueError('Invalid inference stride or batch size')
    xs = list(positions(0, max(0, g.width - window), stride))
    ys = list(positions(0, max(0, g.height - window), stride))
    width, height = min(window, g.width), min(window, g.height)
    ramp = np.minimum(np.arange(1, window + 1), np.arange(window, 0, -1))
    weight = np.outer(ramp, ramp).astype(np.float32)[:height, :width]
    sums = np.zeros((height, g.width), dtype=np.float32)
    weights = np.zeros_like(sums)
    for row, y in enumerate(ys):
        band = Rect(0, y, g.width, y + height)
        raw = slide.read(band)
        skipped = skip.pixels(band)
        for i in range(0, len(xs), batch_size):
            starts = [x for x in xs[i:i + batch_size] if not skipped[:, x:x + width].all()]
            if not starts:
                continue
            windows = np.stack([raw[:, x:x + width] for x in starts])
            if (height, width) != (window, window):
                windows = np.pad(windows, ((0, 0), (0, window - height), (0, window - width)),
                                 mode='edge')
            predictions = predict(intensity.encode(windows))
            if predictions.shape != windows.shape or not np.isfinite(predictions).all():
                raise ValueError('Generator returned an invalid prediction')
            for x, prediction in zip(starts, predictions):
                sums[:, x:x + width] += prediction[:height, :width] * weight
                weights[:, x:x + width] += weight
        count = (ys[row + 1] if row + 1 < len(ys) else g.height) - y
        active = ~skipped[:count]
        if np.any(weights[:count][active] <= 0):
            raise RuntimeError('A restored pixel has no contributing windows')
        mean = np.divide(sums[:count], weights[:count], out=np.zeros_like(sums[:count]),
                         where=active)
        result = intensity.decode(mean)
        result[~active] = raw[:count][~active]
        output[y:y + count] = result
        if (row + 1) % 16 == 0 or row + 1 == len(ys):
            logger.info('Restored %d of %d native rows', y + count, g.height)
        for accumulator in (sums, weights):
            accumulator[:height - count] = accumulator[count:]
            accumulator[height - count:] = 0


def tiles(array, tile=256):
    height, width = array.shape
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            yield np.ascontiguousarray(array[y:y + tile, x:x + tile])


def reduced_shape(shape):
    return tuple((size + 1) // 2 for size in shape)


def reduce_level(source, target):
    # Average 2x2 groups, extending edge pixels by replication for odd dimensions.
    height, width = source.shape
    for y in range(0, target.shape[0], 128):
        raw = np.asarray(source[2 * y:min(2 * (y + 128), height)])
        raw = np.pad(raw, ((0, raw.shape[0] % 2), (0, width % 2)), mode='edge')
        averaged = raw.reshape(raw.shape[0] // 2, 2, -1, 2).mean(axis=(1, 3))
        target[y:y + len(averaged)] = np.rint(averaged).astype(np.uint16)


def restore(slide, skip, intensity, predict, destination, window=256, stride=128, batch_size=8):
    destination = Path(destination).resolve()
    if destination == slide.path or destination.exists():
        raise FileExistsError(destination)
    g = slide.geometry
    with TemporaryDirectory(prefix='.restore-', dir=destination.parent) as work:
        work = Path(work)
        shapes = [(g.height, g.width)]
        while max(shapes[-1]) > 256:
            shapes.append(reduced_shape(shapes[-1]))
        level = np.memmap(work / 'level0', mode='w+', dtype=np.uint16, shape=shapes[0])
        blend(slide, skip, intensity, predict, level, window, stride, batch_size)
        temporary = work / 'result.ome.tif'
        with tifffile.TiffWriter(temporary, ome=True, bigtiff=True) as writer:
            options = dict(tile=(256, 256), compression='deflate', dtype=np.uint16,
                           photometric='minisblack')
            writer.write(tiles(level), shape=shapes[0], subifds=len(shapes) - 1 or None,
                         metadata={'axes': 'YX', 'PhysicalSizeX': g.sx, 'PhysicalSizeY': g.sy,
                                   'PhysicalSizeXUnit': 'µm', 'PhysicalSizeYUnit': 'µm'}, **options)
            for index, shape in enumerate(shapes[1:], 1):
                reduced = np.memmap(work / f'level{index}', mode='w+', dtype=np.uint16, shape=shape)
                reduce_level(level, reduced)
                writer.write(tiles(reduced), shape=shape, subfiletype=1, **options)
                del level
                (work / f'level{index - 1}').unlink()
                level = reduced
            del level
        with Slide(temporary) as result:
            if result.geometry != g or not result.tiff.is_bigtiff:
                raise ValueError('Restored BigTIFF calibration or geometry did not round trip')
            if [level.shape for level in result.levels] != shapes:
                raise ValueError('Restored OME pyramid has unexpected dimensions')
            for i in range(len(shapes)):
                array = result.array(i)
                if array.dtype != np.uint16:
                    raise ValueError(f'Pyramid level {i} is not uint16')
                array[:1, :1]
                array[-1:, -1:]
        temporary.rename(destination)
