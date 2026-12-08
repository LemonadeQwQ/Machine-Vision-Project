"""Recompute report CV, training-error, timing and parameter tables from public data.

Standard library only; no model, images, training, inference or file output.
"""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reports/reproducibility'
CLASSES = ('AKIEC', 'BCC', 'BKL', 'DF', 'INF', 'MEL', 'NV', 'SCCKA', 'VASC')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def classification_metrics(rows, prediction_column):
    matrix = [[0] * 9 for _ in range(9)]
    for row in rows:
        matrix[CLASSES.index(row['label'])][CLASSES.index(row[prediction_column])] += 1
    support = [sum(r) for r in matrix]
    predicted = [sum(r[i] for r in matrix) for i in range(9)]
    f1 = [2 * matrix[i][i] / (support[i] + predicted[i]) if support[i] + predicted[i] else 0 for i in range(9)]
    return {'macro_f1': mean(f1), 'accuracy': sum(matrix[i][i] for i in range(9)) / len(rows)}


def parameter_counts(experiment, metadata_dim=28):
    """Count model matrices/affine vectors without loading pretrained weights.

    ResNet excludes fc; layer4 is trainable. PanDerm_Base includes 12 blocks,
    with its last two blocks and final norm trainable. MONET includes only the
    frozen vision encoder and projection; cached text features are buffers.
    """
    resnet, resnet_train = 23508032, 14964736
    panderm, panderm_train = 85807872, 14178816
    monet = 303966208
    single = experiment in ('E00', 'E01', 'E03', 'E04', 'E05')
    metadata = experiment in ('E08', 'E10', 'E11', 'E12', 'E13') or experiment.startswith('E14-')
    gate = experiment == 'E11' or (experiment.startswith('E14-') and 'G' in experiment[4:])
    use_p = experiment == 'E12' or (experiment.startswith('E14-') and 'P' in experiment[4:])
    use_m = experiment == 'E13' or (experiment.startswith('E14-') and 'M' in experiment[4:])
    derm_dim = 768 if use_p else 2048
    features = 2048 if single else derm_dim + 2048 + 2
    features += 68 if metadata else 0
    features += 32 if use_m else 0
    head = (features + 1) * 512 + 513 * 9
    extra = (metadata_dim + 1) * 64 if metadata else 0
    if gate:
        extra += (derm_dim + 2048 + 2 + 1) * 128 + 129 * 2
    if use_m:
        extra += 5 * 32 + 2 * 32
    total = (panderm if use_p else resnet) + (0 if single else resnet) + head + extra
    trainable = (panderm_train if use_p else resnet_train) + (0 if single else resnet_train) + head + extra
    return {'total': total + (monet if use_m else 0), 'trainable': trainable, 'metadata_dim': metadata_dim if metadata else 0}


def reproduce():
    runs, history, oof = (read_csv(DATA / name) for name in ('cv_runs.csv', 'cv_history.csv', 'oof_predictions.csv'))
    experiments = list(dict.fromkeys(row['experiment'] for row in runs))
    results = []
    fold_scores = {}
    for experiment in experiments:
        selected_runs = [row for row in runs if row['experiment'] == experiment]
        folds = []
        for run in selected_runs:
            h = [row for row in history if row['experiment'] == experiment and row['fold'] == run['fold']]
            best = next(row for row in h if row['epoch'] == run['best_epoch'])
            saved_metrics = classification_metrics([row for row in oof if row['fold'] == run['fold']], experiment)
            if abs(saved_metrics['macro_f1'] - float(best['val_macro_f1'])) > 1e-9:
                raise ValueError(f'OOF and recorded validation score differ: {experiment} fold {run["fold"]}')
            folds.append({'fold': int(run['fold']), 'best_epoch': int(run['best_epoch']),
                'macro_f1': saved_metrics['macro_f1'], 'train_error_percent': 100 * (1 - float(best['train_accuracy'])),
                'val_error_percent': 100 * (1 - float(best['val_accuracy'])),
                'epoch_seconds': mean(float(row['train_seconds']) + float(row['val_seconds']) for row in h),
                'run_minutes': float(run['run_seconds']) / 60, 'device': run['device']})
        if len(folds) != 5:
            raise ValueError('Expected all five completed folds')
        scores = [row['macro_f1'] for row in folds]
        fold_scores[experiment] = scores
        results.append({'experiment': experiment, 'folds': folds, 'macro_f1_mean': mean(scores),
            'macro_f1_sample_sd': stdev(scores), 'pooled_oof': classification_metrics(oof, experiment),
            **{key: mean(row[key] for row in folds) for key in ('train_error_percent', 'val_error_percent', 'epoch_seconds', 'run_minutes')},
            'parameters': parameter_counts(experiment)})
    return {'metric_scale': 'fractions unless named percent', 'configurations': results,
        'paired_fold_wins': {'E12_over_E10': sum(a > b for a, b in zip(fold_scores['E12'], fold_scores['E10'])),
                            'GPM_over_E12': sum(a > b for a, b in zip(fold_scores['E14-GPM'], fold_scores['E12']))}}


if __name__ == '__main__':
    print(json.dumps(reproduce(), indent=2))
