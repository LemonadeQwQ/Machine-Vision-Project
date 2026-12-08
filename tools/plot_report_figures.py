"""Render vector result figures from the published report evidence (no inference)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from reproduce_report import ROOT, DATA, CLASSES, read_csv, reproduce


def save(fig, directory, name):
    fig.tight_layout()
    for extension in ('pdf', 'svg'):
        fig.savefig(directory / f'{name}.{extension}', bbox_inches='tight')
    plt.close(fig)


def learning_curves(directory, folds, name):
    history = read_csv(DATA / 'cv_history.csv')
    runs = read_csv(DATA / 'cv_runs.csv')
    fig, axes = plt.subplots(len(folds), 2, figsize=(9, 2.4 * len(folds)), squeeze=False)
    for index, fold in enumerate(folds):
        rows = [r for r in history if r['experiment'] == 'E14-GPM' and int(r['fold']) == fold]
        best = int(next(r['best_epoch'] for r in runs if r['experiment'] == 'E14-GPM' and int(r['fold']) == fold))
        epochs = [int(r['epoch']) for r in rows]
        for column, (metric, factor, label) in enumerate([('loss', 1, 'Cross-entropy'), ('macro_f1', 100, 'Macro F1 (%)')]):
            ax = axes[index, column]
            for split, display in [('train', 'Training'), ('val', 'Validation')]:
                ax.plot(epochs, [factor * float(r[f'{split}_{metric}']) for r in rows], label=display)
            ax.axvline(best, color='grey', linestyle=':', label=f'Selected epoch {best}')
            ax.set(title=f'GPM fold {fold}', xlabel='Epoch', ylabel=label)
            ax.legend(fontsize=7)
            ax.grid(alpha=.2)
    save(fig, directory, name)


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    summary = reproduce()['configurations']
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = np.arange(len(summary))
    ax.errorbar(positions, [100*r['macro_f1_mean'] for r in summary],
                yerr=[100*r['macro_f1_sample_sd'] for r in summary], fmt='o', capsize=3)
    ax.set_xticks(positions, [r['experiment'] for r in summary], rotation=60, ha='right')
    ax.set(ylabel='Macro F1 (%)', title='Five-fold means and sample SD (not confidence intervals)')
    ax.grid(axis='y', alpha=.2)
    save(fig, directory, 'cv_comparison')

    counts = read_csv(ROOT / 'DATA/manifests/class_counts.csv')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, split in zip(axes, ('milk_dev', 'milk_holdout', 'isic_train')):
        by_class = {r['class']: int(r['count']) for r in counts if r['split'] == split}
        ax.bar(CLASSES, [by_class[c] for c in CLASSES])
        ax.set(title=split, ylabel='Cases / images')
        ax.tick_params(axis='x', rotation=60)
    save(fig, directory, 'class_distribution')

    final = ROOT / 'reports/experiments/20261122_e14_gpm_final'
    rows = read_csv(final / 'epoch-35/confusion_matrix.csv')
    matrix = np.array([[float(row[c]) for c in CLASSES] for row in rows])
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    view = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(9), CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(9), CLASSES)
    ax.set(xlabel='Predicted class', ylabel='True class', title='Epoch-35 exploratory holdout')
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f'{100*normalized[i,j]:.1f}', ha='center', va='center', fontsize=7,
                    color='white' if normalized[i,j] > .5 else 'black')
    fig.colorbar(view, ax=ax, label='Fraction within true class')
    save(fig, directory, 'gpm_holdout_confusion_normalized')
    learning_curves(directory, [0], 'gpm_fold0_learning_curve')
    learning_curves(directory, list(range(5)), 'gpm_learning_curves')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
