"""Coordinate-guided sampling and review manifests."""
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile

from .intensity import acquired_range
from .slide import Rect


FIELDS = ('vertical_x_um', 'horizontal_y_um', 'out_of_focus_boxes_um')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def annotations(config, g):
    result = {}
    for field in FIELDS:
        values = config.get(field)
        if not isinstance(values, list):
            raise ValueError(f'{field} must be a list')
        for i, value in enumerate(values):
            label = f'{field}[{i}]'
            if field == FIELDS[0]:
                x = g.line(value, 'x', label)
                rect = Rect(x, 0, x + 1, g.height)
            elif field == FIELDS[1]:
                y = g.line(value, 'y', label)
                rect = Rect(0, y, g.width, y + 1)
            else:
                rect = g.box(value, label)
            result[label] = rect
    return result


class BlockMask:
    """Boolean mask registered to the level-zero origin on a native-pixel grid."""

    def __init__(self, blocks, block_size, geometry):
        self.blocks = np.asarray(blocks, dtype=bool)
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError('Mask block size must be positive')
        b = self.block_size
        expected = ((geometry.height + b - 1) // b, (geometry.width + b - 1) // b)
        if self.blocks.shape != expected:
            raise ValueError(f'Mask shape must be {expected}')
        self.components, _ = ndimage.label(self.blocks)

    @classmethod
    def load(cls, path, geometry):
        with np.load(path, allow_pickle=False) as mask:
            if tuple(mask['native_shape']) != (geometry.height, geometry.width):
                raise ValueError(f'{path} native dimensions do not match the image')
            return cls(mask['blocks'], mask['block_size'].item(), geometry)

    def save(self, path, geometry):
        np.savez_compressed(path, blocks=self.blocks, block_size=self.block_size,
                            native_shape=(geometry.height, geometry.width))

    def component(self, rect):
        b = self.block_size
        region = self.components[rect.y0 // b:(rect.y1 - 1) // b + 1,
                                 rect.x0 // b:(rect.x1 - 1) // b + 1]
        label = region[0, 0]
        return label if label and np.all(region == label) else 0

    def pixels(self, rect):
        b = self.block_size
        return self.blocks[np.arange(rect.y0, rect.y1)[:, None] // b,
                           np.arange(rect.x0, rect.x1)[None, :] // b]


def positions(first, last, stride):
    """Cover a closed interval with a final anchored position."""
    if first <= last:
        yield from range(first, last, stride)
        yield last


def patch_at(x, y, size):
    return Rect(x - size // 2, y - size // 2, x - size // 2 + size, y - size // 2 + size)


def candidates(labels, g, size, review_only):
    half = size // 2
    affected = defaultdict(set)
    for label, rect in labels.items():
        if label in review_only:
            continue
        if label.startswith(FIELDS[0]):
            centers = ((rect.x0, y) for y in positions(half, g.height - size + half, half))
        elif label.startswith(FIELDS[1]):
            centers = ((x, rect.y0) for x in positions(half, g.width - size + half, half))
        else:
            centers = ((x, y)
                       for y in positions(max(half, rect.y0), min(g.height - size + half, rect.y1 - 1), half)
                       for x in positions(max(half, rect.x0), min(g.width - size + half, rect.x1 - 1), half))
        for x, y in centers:
            affected[patch_at(x, y, size)].add(label)
    return affected


def reference(a, labels, artifacts, exclusions, holdouts, g, mask, size):
    component = mask.component(a)
    offsets = set()
    for label in labels:
        rect = artifacts[label]
        for distance in range(size, 4 * size + 1, size // 2):
            if not label.startswith(FIELDS[1]):
                offsets.update(((distance, 0), (-distance, 0)))
                if label.startswith(FIELDS[2]):
                    offsets.update(((rect.x0 - a.x1 - (distance - size), 0),
                                    (rect.x1 - a.x0 + (distance - size), 0)))
            if not label.startswith(FIELDS[0]):
                offsets.update(((0, distance), (0, -distance)))
                if label.startswith(FIELDS[2]):
                    offsets.update(((0, rect.y0 - a.y1 - (distance - size)),
                                    (0, rect.y1 - a.y0 + (distance - size))))
    offsets = sorted(offsets, key=lambda d: (abs(d[0]) + abs(d[1]), d))
    rejected = Counter()
    for dx, dy in offsets:
        if abs(dx) + abs(dy) > 4 * size:
            break
        b = a.shift(dx, dy)
        if not g.fits(b):
            rejected['image boundary'] += 1
        elif b.intersects(a):
            rejected['affected patch'] += 1
        elif any(b.intersects(rect) for rect in artifacts.values()):
            rejected['marked artifact'] += 1
        elif any(b.intersects(rect) for rect in (*holdouts, *exclusions)):
            rejected['reserved or excluded rectangle'] += 1
        elif mask.component(a.span(b)) != component:
            rejected['gap or tissue boundary'] += 1
        else:
            return b, {}
    return None, dict(rejected)


def pairs(artifacts, g, mask, holdouts, exclusions, roles, size):
    if size < 2 or size % 2:
        raise ValueError('Patch size must be positive and even')
    rejected = []
    selected = []
    for a, initial_labels in sorted(candidates(artifacts, g, size, roles).items()):
        labels = sorted(label for label, rect in artifacts.items() if a.intersects(rect))
        reason = None
        if not g.fits(a):
            reason = 'image boundary'
        elif any(a.intersects(rect) for rect in (*holdouts, *exclusions)):
            reason = 'reserved or excluded rectangle'
        elif any(label in roles for label in labels):
            reason = 'review-only artifact'
        elif not mask.component(a):
            reason = 'gap or tissue boundary'
        else:
            b, failures = reference(a, initial_labels, artifacts, exclusions, holdouts, g, mask, size)
            if b is not None:
                selected.append((a, b, labels))
                continue
            reason = {'no eligible reference': failures}
        rejected.append({'a_px': list(a.__dict__.values()), 'labels': labels, 'reason': reason})
    return selected, rejected


def sample(slide, mask, config, plan, destination, size=256):
    g = slide.geometry
    artifacts = annotations(config, g)
    if not artifacts:
        raise ValueError('Sampling requires at least one annotation')
    holdouts = [g.box(item['box_um'], f'holdouts[{i}]') for i, item in enumerate(plan['holdouts'])]
    if not holdouts:
        raise ValueError('Reserve review rectangles before sampling')
    for index, rect in enumerate(holdouts):
        if any(rect.intersects(other) for other in holdouts[:index]):
            raise ValueError(f'holdouts[{index}] overlaps a prior review rectangle')
    exclusions = [g.box(box, f'exclusions_um[{i}]')
                  for i, box in enumerate(plan.get('exclusions_um', []))]
    roles = plan.get('box_roles', {})
    invalid = set(roles) - {label for label in artifacts if label.startswith(FIELDS[2])}
    if invalid or any(role not in ('train', 'review') for role in roles.values()):
        raise ValueError('box_roles must map annotated box labels to train or review')
    review_only = {label for label, role in roles.items() if role == 'review'}
    selected, rejected = pairs(artifacts, g, mask, holdouts, exclusions, review_only, size)
    intensity = acquired_range(slide, mask) if selected else None
    destination = Path(destination)
    destination.mkdir()
    for name in ('trainA', 'trainB'):
        (destination / name).mkdir()
    manifest = []
    counts = dict.fromkeys(artifacts, 0)
    for a, b, labels in selected:
        uid = f'x{a.x0}_y{a.y0}'
        tifffile.imwrite(destination / 'trainA' / f'{uid}.tif', slide.read(a))
        tifffile.imwrite(destination / 'trainB' / f'{uid}_B.tif', slide.read(b))
        fractions = {}
        for label in labels:
            counts[label] += 1
            if label.startswith(FIELDS[2]):
                rect = artifacts[label]
                intersection = Rect(max(a.x0, rect.x0), max(a.y0, rect.y0),
                                    min(a.x1, rect.x1), min(a.y1, rect.y1))
                fractions[label] = intersection.area / a.area
        manifest.append({'id': uid, 'source': str(slide.path), 'split': 'train', 'status': 'pending',
                         'a_px': list(a.__dict__.values()), 'b_px': list(b.__dict__.values()),
                         'a_um': g.to_um(a), 'b_um': g.to_um(b), 'labels': labels,
                         'blur_fraction': fractions})
    write_json(destination / 'manifest.json', {
        'patch_size': size, 'intensity': asdict(intensity) if intensity else None,
        'counts': counts, 'samples': manifest, 'rejected': rejected,
        'annotations': config, 'plan': plan,
        'review_rectangles': [
            {'source': str(slide.path), 'split': 'review', 'label': item['label'],
             'rect_px': list(rect.__dict__.values()), 'rect_um': g.to_um(rect)}
            for item, rect in zip(plan['holdouts'], holdouts)
        ],
    })
    return counts
