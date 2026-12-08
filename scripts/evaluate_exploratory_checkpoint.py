"""Evaluate a hash-identified refit snapshot without changing its completion flag.

This is the explicit exploratory holdout entry point. src.infer retains its formal
completed-refit restriction. Running this script performs image inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--epoch', type=int, default=35)
    parser.add_argument('--expected-sha256', help='Defaults to the published snapshot hash for --epoch')
    parser.add_argument('--manifest', type=Path, required=True, help='Reconstructed full milk_holdout.csv')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--monet-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='A new evaluation directory')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((ROOT / 'reports/experiments/20261122_e14_gpm_final/artifact_manifest.json').read_text())
    expected = args.expected_sha256
    if expected is None:
        expected = next(row['checkpoint_sha256'] for row in manifest['artifacts'] if row['epoch'] == args.epoch)
    with args.checkpoint.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('Checkpoint SHA256 differs from the requested identity')

    import torch
    from src.data.common import digest, read_csv
    from src.data.manifest import validate_rows
    from src.evaluate import evaluate_files
    from src.experiment import configure_runtime, epoch, load_checkpoint, loader, predictions
    from src.metadata_features import MetadataEncoder
    from src.models.factory import build_model, prepare_model, restore_model

    checkpoint = load_checkpoint(args.checkpoint)
    config = dict(checkpoint['config'])
    total = int(config['max_epochs'])
    if (config['experiment'] != 'E14-GPM' or checkpoint.get('phase') != 'development_refit'
            or checkpoint['epoch'] != args.epoch
            or checkpoint.get('refit_complete') is not (args.epoch == total)):
        raise ValueError('Snapshot phase, epoch or completion identity differs')
    version_path = args.manifest.parent / 'version.json'
    version = json.loads(version_path.read_text(encoding='utf-8'))
    if (digest(version_path) != checkpoint['inputs']['manifest_sha256']
            or digest(args.manifest) != version['files']['milk_holdout.csv']):
        raise ValueError('Holdout manifest differs from the frozen training protocol')
    rows = validate_rows(read_csv(args.manifest), args.data_root.resolve())
    if len(rows) != 1037 or any(row['split'] != 'holdout' for row in rows):
        raise ValueError('Expected the fixed 1,037-case holdout')
    config.update(data_root=str(args.data_root.resolve()), workers=args.workers)
    encoder = MetadataEncoder.from_dict(checkpoint['metadata'])
    model = build_model(config, encoder.output_dim, initialize=False,
                        components=checkpoint['inputs']['components'], monet_dir=args.monet_dir.resolve())
    restore_model(model, checkpoint['model'], config)
    device = torch.device(args.device)
    configure_runtime(config, device)
    prepare_model(model, config, device)
    result = epoch(model, loader(rows, config, encoder, False, device), torch.nn.CrossEntropyLoss(), config, device)
    if result['ids'] != [row['sample_id'] for row in rows]:
        raise ValueError('Inference ID order differs from the frozen manifest')
    args.output.mkdir(parents=True)
    prediction_path = args.output / 'predictions.csv'
    predictions(prediction_path, result)
    metrics = evaluate_files(args.manifest, prediction_path, args.output / 'evaluation',
        class_names=manifest['class_order'], id_column='sample_id', model_name=f'E14-GPM exploratory epoch {args.epoch}')
    print(json.dumps({'role': 'exploratory', 'epoch': args.epoch,
                      'refit_complete': checkpoint['refit_complete'], 'metrics': metrics}, indent=2))


if __name__ == '__main__':
    main()
