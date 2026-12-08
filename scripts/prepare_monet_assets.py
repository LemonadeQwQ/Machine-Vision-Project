"""Acquire or verify the eight pinned MONET files and write their required receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(directory, download=False):
    pin_path = ROOT / 'configs/assets/monet.json'
    pin = json.loads(pin_path.read_text(encoding='utf-8'))
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in pin['sha256'].items():
        target = directory / name
        if not target.exists():
            if not download:
                raise FileNotFoundError(f'{target}; supply the file or pass --download')
            url = f"https://huggingface.co/{pin['repository']}/resolve/{pin['revision']}/{name}"
            with urlopen(url, timeout=120) as response, target.open('xb') as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        if digest(target) != expected:
            raise ValueError(f'SHA256 mismatch: {target}; do not use this asset')
        print(f'Verified {name}', flush=True)
    receipt = directory / 'download_manifest.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf-8')) != pin:
        raise ValueError(f'Existing acquisition receipt differs: {receipt}')
    if not receipt.exists():
        receipt.write_bytes(pin_path.read_bytes())
    print(f'Pinned MONET assets ready: {directory}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--download', action='store_true', help='Fetch missing files from the fixed official revision')
    args = parser.parse_args()
    prepare(args.directory, args.download)
