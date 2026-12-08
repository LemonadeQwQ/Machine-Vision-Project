"""Extract only the official Training ZIPs and build the image inventories used by src.data.

Preserves original ZIP entry order and CSV serialization from the archived data audit.
The official Test archives are not required or read.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('image_id', 'relative_path', 'bytes', 'sha256', 'width', 'height', 'mode')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(data_root):
    data_root = data_root.resolve()
    pins = json.loads((ROOT / 'configs/data/source_files.json').read_text(encoding='utf-8'))
    sources = {row['file']: row for row in pins['files']}
    for dataset, prefix, expected_count in [('MILK10k', 'MILK10k', 10480), ('ISIC2019', 'ISIC_2019', 25331)]:
        relative = f'{dataset}/{prefix}_Training_Input.zip'
        archive = data_root / relative
        if digest(archive) != sources[relative]['sha256']:
            raise ValueError(f'Official archive SHA256 mismatch: {archive}')
        folder = data_root / dataset
        inventory, seen = [], set()
        with zipfile.ZipFile(archive) as z:
            entries = z.infolist()
            if len({entry.filename for entry in entries}) != len(entries):
                raise ValueError('Duplicate ZIP member')
            for entry in entries:
                member = PurePosixPath(entry.filename)
                if (member.is_absolute() or '..' in member.parts or ':' in entry.filename
                        or '\\' in entry.filename or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise ValueError(f'Unsafe ZIP member: {entry.filename}')
                target = folder.joinpath(*member.parts)
                if not target.resolve().is_relative_to(folder):
                    raise ValueError('ZIP member escapes dataset directory')
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                content = z.read(entry)  # Also checks the stored CRC.
                checksum = hashlib.sha256(content).hexdigest()
                if target.exists():
                    if digest(target) != checksum:
                        raise ValueError(f'Existing extracted file differs: {target}')
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as stream:
                        stream.write(content)
                if target.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                    continue
                if target.stem in seen:
                    raise ValueError('Duplicate image ID')
                seen.add(target.stem)
                with Image.open(io.BytesIO(content)) as image:
                    width, height, mode = image.width, image.height, image.mode
                    image.verify()
                inventory.append(dict(zip(FIELDS, [target.stem, target.relative_to(data_root).as_posix(),
                    len(content), checksum, width, height, mode])))
        if len(inventory) != expected_count:
            raise ValueError(f'{dataset}: expected {expected_count} images, found {len(inventory)}')
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(inventory)
        content = buffer.getvalue().encode('utf-8')
        output = data_root / '_audit' / f'{dataset}_Training_images.csv'
        if output.exists() and output.read_bytes() != content:
            raise ValueError(f'Existing inventory differs: {output}')
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
        print(f'{dataset}: {len(inventory)} images; inventory SHA256 {digest(output)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data_root)
