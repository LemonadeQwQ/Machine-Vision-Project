"""Recompute the nine stopping-epoch results and paired intervals from saved CSVs.

No images, model loading, training or inference are used. Output defaults to stdout.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'reports/experiments/20261122_e14_gpm_final'
CLASSES = ('AKIEC', 'BCC', 'BKL', 'DF', 'INF', 'MEL', 'NV', 'SCCKA', 'VASC')
EPOCHS = (1, 5, 10, 15, 20, 25, 30, 35, 46)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def metrics(codes):
    matrix = np.bincount(codes, minlength=81).reshape(9, 9)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * matrix.diagonal(), denominator,
                   out=np.zeros(9, dtype=float), where=denominator != 0)
    return float(f1.mean()), int(matrix.trace())


def summarize(truth, predictions, replicates=10000, seed=42, baseline=46):
    """The same PCG64 case draw is used for every model in each replicate."""
    epochs = tuple(sorted(predictions))
    if baseline not in epochs or len(truth) == 0 or replicates < 1:
        raise ValueError('A baseline, cases and positive replicate count are required')
    codes = {e: 9 * truth + predictions[e] for e in epochs}
    point = {e: metrics(codes[e]) for e in epochs}
    alternatives = tuple(e for e in epochs if e != baseline)
    deltas = np.empty((replicates, len(alternatives)))
    rng = np.random.Generator(np.random.PCG64(seed))
    for i in range(replicates):
        indices = rng.integers(0, len(truth), size=len(truth))
        reference = metrics(codes[baseline][indices])[0]
        for j, e in enumerate(alternatives):
            deltas[i, j] = 100 * (metrics(codes[e][indices])[0] - reference)
    bounds = np.percentile(deltas, [2.5, 97.5], axis=0, method='linear')
    return {
        'role': 'exploratory', 'n_cases': len(truth), 'class_order': list(CLASSES),
        'results': {e: {'macro_f1': point[e][0], 'correct': point[e][1],
                        'accuracy': point[e][1] / len(truth)} for e in epochs},
        'paired': {'replicates': replicates, 'seed': seed, 'bit_generator': 'PCG64',
                   'baseline_epoch': baseline, 'units': 'percentage points',
                   'method': 'ordinary case bootstrap; common draws; linear percentile 95% intervals',
                   'differences': {e: {'delta_pp': 100 * (point[e][0] - point[baseline][0]),
                                       'ci95_pp': bounds[:, j].tolist()}
                                   for j, e in enumerate(alternatives)}}}


def load_predictions(directory, labels_path=None):
    labels = read_csv(labels_path or directory / 'holdout_labels.csv')
    ids = [row['sample_id'] for row in labels]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate label IDs')
    truth = np.array([CLASSES.index(row['label']) for row in labels], dtype=np.int64)
    predictions = {}
    for e in EPOCHS:
        rows = read_csv(directory / f'epoch-{e:02d}/predictions.csv')
        by_id = {row['sample_id']: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != set(ids):
            raise ValueError(f'Epoch {e}: prediction coverage differs from labels')
        probabilities = np.array([[float(by_id[sid][c]) for c in CLASSES] for sid in ids])
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
            raise ValueError(f'Epoch {e}: invalid probability rows')
        predictions[e] = probabilities.argmax(axis=1)
    return truth, predictions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DEFAULT)
    parser.add_argument('--labels', type=Path, help='Optional full or minimal label CSV; its order defines the bootstrap draws')
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    truth, predictions = load_predictions(args.directory, args.labels)
    print(json.dumps(summarize(truth, predictions, args.replicates, args.seed), indent=2))
