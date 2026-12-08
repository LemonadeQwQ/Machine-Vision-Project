"""Run one refit trajectory and retain the requested completed-epoch snapshots.

Uses the source tree's normal refit checks, including its CV/source fingerprint check.
This command trains a model; it is not needed to recompute the published tables.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cv-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[1, 5, 10, 15, 20, 25, 30, 35, 46])
    args = parser.parse_args()
    source, output = args.source_root.resolve(), args.output.resolve()
    summary = json.loads(args.cv_summary.resolve().read_text(encoding='utf-8'))
    total = int(summary['refit_epochs'])
    keep = set(args.epochs)
    if not keep or min(keep) < 1 or max(keep) > total or total not in keep:
        raise ValueError('Retained epochs must lie in the refit trajectory and include its final epoch')
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    sys.path.insert(0, str(source))
    os.chdir(source)
    from src import experiment
    trajectory, snapshots = output / 'trajectory', output / 'checkpoints'
    snapshots.mkdir(parents=True)
    original_save = experiment.save_checkpoint

    def save_and_retain(path, value):
        original_save(path, value)
        e = value['epoch']
        if Path(path) == trajectory / 'last.pt' and e in keep:
            if value['phase'] != 'development_refit' or value['refit_complete'] is not (e == total):
                raise ValueError(f'Unexpected checkpoint identity at epoch {e}')
            target = snapshots / f'epoch-{e:02d}.pt'
            if target.exists():
                raise FileExistsError(target)
            # save_checkpoint replaces last.pt atomically, so a retained hard link
            # continues to reference this epoch. Copy on filesystems without links.
            try:
                os.link(path, target)
            except OSError:
                shutil.copyfile(path, target)
            print(f'Retained {target.name}', flush=True)

    experiment.save_checkpoint = save_and_retain
    try:
        experiment.run(summary['config'], 0, trajectory, refit_summary=summary)
    finally:
        experiment.save_checkpoint = original_save
    if {p.name for p in snapshots.iterdir()} != {f'epoch-{e:02d}.pt' for e in keep}:
        raise RuntimeError('The requested snapshot set is incomplete')


if __name__ == '__main__':
    main()
