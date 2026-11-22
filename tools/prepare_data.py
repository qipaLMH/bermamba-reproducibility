#!/usr/bin/env python3
"""Verify release assets and unpack the known CSV members into experiment paths."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {
    'politifact.zip': {
        'politifact_fake.csv': 'politifact/politifact_fake.csv',
        'politifact_real.csv': 'politifact/politifact_real.csv',
    },
    'gossipcop_fake.zip': {'gossipcop_fake.csv': 'gossipcop/gossipcop_fake.csv'},
    'gossipcop_real.zip': {'gossipcop_real.csv': 'gossipcop/gossipcop_real.csv'},
    'ISOT.zip': {
        'News_Dataset/Fake.csv': 'isot/Fake.csv',
        'News_Dataset/True.csv': 'isot/True.csv',
    },
}


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def prepare(archive_dir, data_dir, with_entropy):
    files = json.loads((ROOT / 'docs/materials.json').read_text(encoding='utf-8'))['assets']
    keys = list(MEMBERS)
    if with_entropy:
        keys.append('offline_entropy.bin')
    for name in keys:
        path = archive_dir / name
        expected = files[name]
        if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise SystemExit(f'Missing or mismatched release asset: {path}')

    for name, members in MEMBERS.items():
        with ZipFile(archive_dir / name) as archive:
            for member, relative in members.items():
                dest = data_dir / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_suffix(dest.suffix + '.part')
                with archive.open(member) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                temporary.replace(dest)
                print(dest)
    if with_entropy:
        dest = data_dir / 'offline_entropy.bin'
        source = archive_dir / dest.name
        if source.resolve() != dest.resolve():
            temp = data_dir / 'offline_entropy.bin.part'
            shutil.copyfile(source, temp)
            temp.replace(dest)
        print(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_dir', type=Path, help='Directory containing downloaded release assets')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--with-entropy', action='store_true', help='Also verify and copy the 500 MiB mask buffer')
    args = parser.parse_args()
    prepare(args.archive_dir, args.data_dir, args.with_entropy)
