"""Slide overlays and image review figures."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import tifffile

from .sampling import annotations, BlockMask, FIELDS
from .slide import Rect


def display_limits(image):
    low, high = np.percentile(image, [2, 99.8])
    return low, max(high, low + 1)


def show(axis, image, g, title, limits, rect=None, cmap='gray'):
    rect = rect or Rect(0, 0, g.width, g.height)
    left, top, right, bottom = g.to_um(rect)
    artist = axis.imshow(image, extent=(left, right, bottom, top), cmap=cmap,
                         vmin=limits[0], vmax=limits[1], interpolation='nearest')
    axis.set(title=title, xlabel='x (µm)', ylabel='y (µm)')
    return artist


def outline(axis, g, rect, color, label=None):
    x0, y0, x1, y1 = g.to_um(rect)
    axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                             fill=False, edgecolor=color, linewidth=0.9))
    if label:
        axis.text(x0, y0, label, color=color, fontsize=7, clip_on=True)


def tissue_proposal(dapi, overview, threshold, block_size=64, fraction=0.9):
    g = dapi.geometry
    if not 0 < fraction <= 1 or block_size <= 0:
        raise ValueError('Invalid tissue fraction or block size')
    # Assign overview pixels by their footprint on the independently scaled axes.
    h, w = overview.shape
    y = ((np.arange(h) + 0.5) * g.height / h).astype(int) // block_size
    x = ((np.arange(w) + 0.5) * g.width / w).astype(int) // block_size
    rows = (g.height + block_size - 1) // block_size
    cols = (g.width + block_size - 1) // block_size
    bins = (y[:, None] * cols + x).ravel()
    total = np.bincount(bins, minlength=rows * cols)
    tissue = np.bincount(bins, weights=(overview > threshold).ravel(), minlength=rows * cols)
    blocks = ((total > 0) & (tissue >= total * fraction)).reshape(rows, cols)
    return BlockMask(blocks, block_size, g)


def preview(slide, dapi, config, tissue=None, skip=None, landmarks=(), holdouts=()):
    g = slide.geometry
    if dapi.geometry != g:
        raise ValueError('DAPI/CD3e geometry differs, register the images before proposing a mask')
    raw, context = slide.overview(), dapi.overview()
    figure, axes = plt.subplots(2, 1, figsize=(16, 13), constrained_layout=True)
    for axis, image, title in zip(axes, (raw, context), ('CD3e', 'Same-round DAPI')):
        extent = show(axis, image, g, title, display_limits(image)).get_extent()
        for mask, color in ((tissue, 'lime'), (skip, 'magenta')):
            if mask is not None:
                h, w = image.shape
                y = ((np.arange(h) + 0.5) * g.height / h).astype(int) // mask.block_size
                x = ((np.arange(w) + 0.5) * g.width / w).astype(int) // mask.block_size
                overlay = np.empty((h, w, 4), dtype=np.float32)
                overlay[..., :3] = to_rgb(color)
                overlay[..., 3] = 0.25 * mask.blocks[y[:, None], x]
                axis.imshow(overlay, extent=extent, interpolation='nearest')
        for label, rect in annotations(config, g).items():
            if label.startswith(FIELDS[0]):
                axis.axvline(rect.x0 * g.sx, color='orange', linewidth=0.8)
            elif label.startswith(FIELDS[1]):
                axis.axhline(rect.y0 * g.sy, color='orange', linewidth=0.8)
            else:
                outline(axis, g, rect, 'orange', label)
        for label, xy in landmarks:
            axis.plot(*xy, marker='+', color='cyan')
            axis.annotate(label, xy, color='cyan')
        for label, rect in holdouts:
            outline(axis, g, rect, 'cyan', label)
    return figure


def contact_sheet(samples, root):
    if not samples:
        raise ValueError('No pairs to display')
    figure, axes = plt.subplots(len(samples), 2, squeeze=False,
                                figsize=(9, 2.7 * len(samples)), constrained_layout=True)
    for row, (ax_a, ax_b) in zip(samples, axes):
        uid = row['id']
        a = tifffile.imread(Path(root) / 'trainA' / f'{uid}.tif')
        b = tifffile.imread(Path(root) / 'trainB' / f'{uid}_B.tif')
        low, high = display_limits(np.stack((a, b)))
        for axis, patch, title in ((ax_a, a, f'{uid} A · {row["status"]}'), (ax_b, b, f'{uid} B')):
            axis.imshow(patch, cmap='gray', vmin=low, vmax=high)
            axis.set_title(title)
            axis.axis('off')
        if row['blur_fraction']:
            fractions = ', '.join(f'{value:.0%}' for value in row['blur_fraction'].values())
            ax_a.set_title(f'{uid} A · {row["status"]} · affected {fractions}')
    return figure


def comparison(slide, restored, title, rect=None, limits=None):
    g = slide.geometry
    if restored.geometry != g:
        raise ValueError('Raw and corrected images must share the same geometry')
    if rect:
        raw, corrected = slide.read(rect), restored.read(rect)
    else:
        # A common sampling grid is needed because input and output pyramid rounding can differ.
        width = min(g.width, 1600)
        height = max(1, round(g.height * width / g.width))
        images = []
        for image in (slide, restored):
            overview = image.overview()
            y = ((np.arange(height) + 0.5) * overview.shape[0] / height).astype(int)
            x = ((np.arange(width) + 0.5) * overview.shape[1] / width).astype(int)
            images.append(overview[np.ix_(y, x)])
        raw, corrected = images
    limits = display_limits(raw) if limits is None else limits
    if len(limits) != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError(f'{title} needs two increasing finite display limits')
    difference = corrected.astype(np.int32) - raw
    limit = max(1, np.percentile(np.abs(difference), 99.8))
    figure, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    figure.suptitle(title)
    show(axes[0], raw, g, 'Raw', limits, rect)
    show(axes[1], corrected, g, 'Corrected', limits, rect)
    artist = show(axes[2], difference, g, 'Corrected − raw', (-limit, limit), rect, 'RdBu_r')
    figure.colorbar(artist, ax=axes[2], shrink=0.5, label='Intensity codes')
    return figure
