"""CPU preview and sampling, generator restoration, and visual review."""
import argparse
from contextlib import ExitStack
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from .intensity import Intensity
from .sampling import BlockMask, read_json, sample, write_json
from .slide import Slide


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    stages = root.add_subparsers(dest='stage', required=True)
    for name in ('preview', 'sample', 'restore', 'review'):
        stage = stages.add_parser(name)
        stage.add_argument('--source', type=Path, required=True)
        stage.add_argument('--run', type=Path, required=True)
    preview = stages.choices['preview']
    preview.add_argument('--dapi', type=Path, required=True)
    preview.add_argument('--annotations', type=Path, required=True)
    preview.add_argument('--plan', type=Path)
    preview.add_argument('--tissue', type=Path)
    preview.add_argument('--skip', type=Path)
    preview.add_argument('--dapi-threshold', type=float)
    sampling = stages.choices['sample']
    sampling.add_argument('--annotations', type=Path, required=True)
    sampling.add_argument('--plan', type=Path, required=True)
    sampling.add_argument('--tissue', type=Path, required=True)
    sampling.add_argument('--skip', type=Path, required=True)
    sampling.add_argument('--patch-size', type=int, default=256)
    sampling.add_argument('--name', default='patches', help='new subdirectory within the run')
    restore = stages.choices['restore']
    restore.add_argument('--skip', type=Path, required=True)
    restore.add_argument('--checkpoint', type=Path, required=True)
    restore.add_argument('--device', default='cpu')
    restore.add_argument('--batch-size', type=int, default=8)
    review = stages.choices['review']
    review.add_argument('--corrected', type=Path, required=True)
    review.add_argument('--plan', type=Path, required=True)
    return root


def save_figure(figure, path, dpi=150):
    import matplotlib.pyplot as plt

    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def run_preview(args, slide, stack):
    from .review import preview, tissue_proposal

    dapi = stack.enter_context(Slide(args.dapi))
    g = slide.geometry
    if dapi.geometry != g:
        raise ValueError('DAPI geometry must match CD3e')
    tissue = BlockMask.load(args.tissue, g) if args.tissue else None
    skip = BlockMask.load(args.skip, g) if args.skip else None
    if args.dapi_threshold is not None:
        if tissue is not None:
            raise ValueError('Supply either a tissue mask or a DAPI threshold')
        tissue = tissue_proposal(dapi, dapi.overview(), args.dapi_threshold)
        tissue.save(args.run / 'tissue_proposal.npz', g)
    plan = read_json(args.plan) if args.plan else {}
    holdouts = [(item['label'], g.box(item['box_um'], f'holdouts[{i}]'))
                for i, item in enumerate(plan.get('holdouts', []))]
    figure = preview(slide, dapi, read_json(args.annotations), tissue, skip,
                     plan.get('landmarks', {}).items(), holdouts)
    save_figure(figure, args.run / 'overview.png')


def run_sample(args, slide):
    from .review import contact_sheet

    g = slide.geometry
    tissue = BlockMask.load(args.tissue, g)
    skip = BlockMask.load(args.skip, g)
    if tissue.block_size != skip.block_size or (tissue.blocks & skip.blocks).any():
        raise ValueError('Tissue and skipped masks must share a grid and be disjoint')
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        raise ValueError('Sample name must be a single directory name')
    target = args.run / args.name
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix='.sample-', dir=args.run) as work:
        patches = Path(work) / 'patches'
        counts = sample(slide, tissue, read_json(args.annotations),
                        read_json(args.plan), patches, args.patch_size)
        manifest = read_json(patches / 'manifest.json')
        for i in range(0, len(manifest['samples']), 8):
            figure = contact_sheet(manifest['samples'][i:i + 8], patches)
            save_figure(figure, patches / f'pairs_{i // 8 + 1:03}.png', dpi=100)
        record_paths(args, patches / 'paths.json')
        patches.rename(target)
    for label, count in counts.items():
        print(f'{label}: {count}')


def run_restore(args, slide):
    from .restoration import restore
    from .training import fork_revision, load_predictor

    skip = BlockMask.load(args.skip, slide.geometry)
    info = read_json(args.checkpoint.parent / 'training.json')
    if info['window'] != 256 or not args.checkpoint.name.endswith('_net_G_A.pth'):
        raise ValueError('Use an A-to-B generator checkpoint trained on 256-pixel patches')
    predict = load_predictor(args.checkpoint, info['options'], args.device)
    destination = args.run / 'corrected.ome.tif'
    restore(slide, skip, Intensity(**info['intensity']), predict,
            destination, batch_size=args.batch_size)
    write_json(args.run / 'restoration.json', {
        'output': str(destination), 'passes': 1, 'intensity_floor': False,
        'window': 256, 'stride': 128, 'intensity': info['intensity'],
        'weights': 'positive separable triangular', 'skipped_pixels': 'copied exactly',
        'checkpoint': str(args.checkpoint), 'training_revision': info['fork_revision'],
        'restoration_revision': fork_revision(),
    })


def run_review(args, slide, stack):
    from .review import comparison

    restored = stack.enter_context(Slide(args.corrected))
    g = slide.geometry
    review = args.run / 'review'
    review.mkdir(exist_ok=True)
    save_figure(comparison(slide, restored, 'Whole slide'), review / 'overview.png')
    plan = read_json(args.plan)
    index = {}
    for i, item in enumerate(plan['holdouts']):
        rect = g.box(item['box_um'], f'holdouts[{i}]')
        filename = f'holdout_{i:02}.png'
        save_figure(comparison(slide, restored, item['label'], rect, item.get('display_limits')), review / filename)
        index[filename] = item
    write_json(review / 'index.json', index)


def record_paths(args, path):
    write_json(path, {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()})


def main():
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.run.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        slide = stack.enter_context(Slide(args.source))
        if args.stage == 'preview':
            run_preview(args, slide, stack)
        elif args.stage == 'sample':
            run_sample(args, slide)
        elif args.stage == 'restore':
            run_restore(args, slide)
        else:
            run_review(args, slide, stack)
    if args.stage != 'sample':
        record_paths(args, args.run / f'{args.stage}_paths.json')


if __name__ == '__main__':
    main()
