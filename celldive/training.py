"""Training provenance and A-to-B generator reload."""
from hashlib import sha256
from pathlib import Path
import random
import subprocess

import numpy as np

from .sampling import read_json, write_json


def seed_training(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fork_revision():
    return subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1], text=True).strip()


def record_training(opt, directory):
    directory = Path(directory)
    manifest_path = Path(opt.dataroot).resolve() / 'manifest.json'
    manifest = read_json(manifest_path)
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    options = vars(opt).copy()
    options.update(dataroot=str(manifest_path.parent), checkpoints_dir=str(Path(opt.checkpoints_dir).resolve()))
    # max_dataset_size defaults to infinity, which is not a JSON number.
    if options['max_dataset_size'] == float('inf'):
        options['max_dataset_size'] = None
    write_json(directory / 'training.json', {
        'options': options, 'intensity': manifest['intensity'], 'window': manifest['patch_size'],
        'manifest': str(manifest_path), 'manifest_sha256': digest,
        'training_ids': [row['id'] for row in manifest['samples']
                         if row['split'] == 'train' and row['status'] == 'approved'],
        'fork_revision': fork_revision(),
    })


def load_predictor(checkpoint, options, device):
    import torch
    from models.networks import define_G

    net = define_G(1, 1, options['ngf'], options['netG'], options['norm'],
                   not options['no_dropout'], options['init_type'], options['init_gain'])
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    net.to(device, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def predict(windows):
        inputs = torch.from_numpy(windows[:, None]).to(device)
        return net(inputs)[:, 0].cpu().numpy()

    return predict
