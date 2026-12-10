"""Reviewed, paired native-resolution uint16 Cell DIVE tiles."""
from pathlib import Path

import numpy as np
import tifffile
import torch

from celldive.intensity import Intensity
from celldive.sampling import read_json
from data.base_dataset import BaseDataset


class CellDiveDataset(BaseDataset):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        parser.set_defaults(input_nc=1, output_nc=1, preprocess='none',
                            no_flip=True, save_epoch_freq=1)
        parser.add_argument('--seed', type=int, default=0)
        return parser

    def __init__(self, opt):
        super().__init__(opt)
        if (opt.input_nc, opt.output_nc, opt.direction, opt.preprocess) != (1, 1, 'AtoB', 'none'):
            raise ValueError('Cell DIVE requires one channel, AtoB and native-size patches')
        self.root = Path(opt.dataroot)
        manifest = read_json(self.root / 'manifest.json')
        self.samples = [row['id'] for row in manifest['samples']
                        if row['split'] == 'train' and row['status'] == 'approved']
        if not self.samples:
            raise ValueError('Approve at least one training pair in the manifest before training')
        if len(set(self.samples)) != len(self.samples):
            raise ValueError('Duplicate approved sample identifiers')
        self.intensity = Intensity(**manifest['intensity'])
        self.patch_size = manifest['patch_size']

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        uid = self.samples[index]
        result = {}
        for domain, suffix in (('A', ''), ('B', '_B')):
            path = self.root / f'train{domain}' / f'{uid}{suffix}.tif'
            pixels = tifffile.imread(path)
            if pixels.dtype != np.uint16 or pixels.shape != (self.patch_size, self.patch_size):
                raise ValueError(f'{path} must be a native uint16 patch')
            result[domain] = torch.from_numpy(self.intensity.encode(pixels)[None])
            result[f'{domain}_paths'] = str(path)
        return result
