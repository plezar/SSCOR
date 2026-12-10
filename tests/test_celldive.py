import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from celldive.intensity import Intensity
from celldive.restoration import restore
from celldive.sampling import BlockMask, annotations, pairs, reference, sample, write_json
from celldive.slide import Geometry, Rect, Slide


def write_slide(path, image):
    tifffile.imwrite(path, image, ome=True, tile=(32, 32),
                     metadata={'axes': 'YX', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.5})


def test_coordinates():
    g = Geometry(320, 90, 0.25, 0.5)
    config = {'vertical_x_um': [2.12, 21.14, 60.5], 'horizontal_y_um': [17.2],
              'out_of_focus_boxes_um': [[1.1, 5.1, 10.35, 15.1], [5.1, 10.1, 12, 18]]}
    result = annotations(config, g)
    assert [r.x0 for r in list(result.values())[:3]] == [8, 85, 242]
    assert result['horizontal_y_um[0]'].y0 == 34
    assert result['out_of_focus_boxes_um[0]'] == Rect(4, 10, 42, 31)
    assert result['out_of_focus_boxes_um[0]'].intersects(result['out_of_focus_boxes_um[1]'])
    for box in ([1, 2, 1, 4], [2, 5, 3, 4], [-1, 0, 2, 3], [0, 0, 81, 12], [0, float('nan'), 2, 3]):
        with pytest.raises(ValueError, match=r'out_of_focus_boxes_um\[2\]'):
            annotations({**config, 'out_of_focus_boxes_um': config['out_of_focus_boxes_um'] + [box]}, g)


def test_reference_avoids_box_edge_gap_and_holdouts():
    g = Geometry(128, 48, 0.25, 0.5)
    line = 'vertical_x_um[0]'
    labels = {line: Rect(40, 0, 41, 48), 'out_of_focus_boxes_um[0]': Rect(63, 0, 66, 48)}
    a = Rect(32, 16, 48, 32)
    blocks = np.ones((48, 128), dtype=bool)
    blocks[12:36, 50:53] = False  # Same component around the gap, but no direct path across it.
    mask = BlockMask(blocks, 1, g)
    holdouts = [Rect(12, 14, 20, 34), Rect(35, 0, 45, 10)]
    b, reasons = reference(a, [line], labels, [], holdouts, g, mask, 16)
    assert b is None
    assert 'marked artifact' in reasons
    assert 'gap or tissue boundary' in reasons
    assert 'reserved or excluded rectangle' in reasons
    selected, _ = pairs(labels, g, mask, holdouts, [], set(), 16)
    assert selected
    for affected, clean, _ in selected:
        assert all(not rect.intersects(reserved) for rect in (affected, clean) for reserved in holdouts)


def test_blur_only_overlapping_boxes_keep_all_labels():
    g = Geometry(130, 83, 1, 1)
    labels = annotations({'vertical_x_um': [], 'horizontal_y_um': [],
                          'out_of_focus_boxes_um': [[52, 40, 59, 47], [55, 43, 61, 50]]}, g)
    mask = BlockMask(np.ones((83, 130), dtype=bool), 1, g)
    selected, _ = pairs(labels, g, mask, [], [], set(), 16)
    assert selected and len({a for a, _, _ in selected}) == len(selected)
    assert any(set(tags) == set(labels) for _, _, tags in selected)
    for a, b, _ in selected:
        assert not a.intersects(b)
        assert all(not b.intersects(rect) for rect in labels.values())


def test_identity_pyramid_round_trip_and_skip(tmp_path):
    source = tmp_path / 'odd.ome.tif'
    raw = np.random.default_rng(7).integers(0, 65536, (263, 577), dtype=np.uint16)
    write_slide(source, raw)
    destination = tmp_path / 'corrected.ome.tif'
    with Slide(source) as slide:
        g = slide.geometry
        blocks = np.zeros((17, 37), dtype=bool)
        blocks[3:7, 8:12] = True
        skip = BlockMask(blocks, 16, g)
        restore(slide, skip, Intensity(600, 64000), lambda windows: windows, destination)
        np.testing.assert_array_equal(tifffile.imread(destination), raw)
        second = tmp_path / 'zero.ome.tif'
        restore(slide, skip, Intensity(600, 64000), np.zeros_like, second)
        with Slide(second) as corrected:
            assert corrected.geometry == g
            assert [level.shape for level in corrected.levels] == [(263, 577), (132, 289), (66, 145)]
            output = corrected.array()[:]
            skipped = skip.pixels(Rect(0, 0, g.width, g.height))
            np.testing.assert_array_equal(output[skipped], raw[skipped])
            assert np.all(output[~skipped] == 32300)


def test_uint16_dataset_training_and_reload(tmp_path):
    from celldive.training import load_predictor
    from data.celldive_dataset import CellDiveDataset

    source = tmp_path / 'train.ome.tif'
    raw = np.tile(np.arange(300, 620, dtype=np.uint16), (192, 1))
    write_slide(source, raw)
    config = {'vertical_x_um': [40], 'horizontal_y_um': [], 'out_of_focus_boxes_um': []}
    plan = {'holdouts': [{'label': 'review', 'box_um': [34, 60, 45, 90]}]}
    patches = tmp_path / 'patches'
    with Slide(source) as slide:
        mask = BlockMask(np.ones(raw.shape, dtype=bool), 1, slide.geometry)
        assert sample(slide, mask, config, plan, patches, size=64)['vertical_x_um[0]'] > 0
    manifest_path = patches / 'manifest.json'
    from celldive.sampling import read_json
    manifest = read_json(manifest_path)
    opt = SimpleNamespace(dataroot=str(patches), input_nc=1, output_nc=1,
                          direction='AtoB', preprocess='none')
    with pytest.raises(ValueError, match='Approve'):
        CellDiveDataset(opt)
    approved = manifest['samples'][0]
    approved['status'] = 'approved'
    write_json(manifest_path, manifest)
    dataset = CellDiveDataset(opt)
    assert len(dataset) == 1
    assert dataset[0]['A'].shape == (1, 64, 64)
    assert dataset[0]['A'][0, 0, 0] != dataset[0]['A'][0, 0, 1]
    np.testing.assert_array_equal(dataset.intensity.decode(dataset[0]['A'][0].numpy()),
                                  raw[Rect(*approved['a_px']).slices])
    subprocess.run([sys.executable, 'train.py', '--dataroot', str(patches), '--dataset_mode',
                    'celldive', '--checkpoints_dir', str(tmp_path), '--name', 'smoke', '--gpu_ids', '-1',
                    '--netG', 'resnet_6blocks', '--ngf', '4', '--ndf', '4', '--n_epochs', '1',
                    '--n_epochs_decay', '0', '--num_threads', '0', '--print_freq', '1'],
                   cwd=Path(__file__).resolve().parents[1], check=True,
                   env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    checkpoint = tmp_path / 'smoke' / 'latest_net_G_A.pth'
    info = read_json(checkpoint.parent / 'training.json')
    assert info['training_ids'] == [approved['id']]
    predict = load_predictor(checkpoint, info['options'], 'cpu')
    assert np.isfinite(predict(dataset[0]['A'].numpy())).all()
