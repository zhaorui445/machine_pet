"""Verify and restore the deduplicated Xiaoman private archive (Python 3.11+)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError('Unsafe archive path: ' + relative)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not args.verify_only and args.target is None:
        parser.error('--target is required for restoration')
    manifest = json.loads((args.archive / '04_清单与校验/归档文件清单.json').read_text(encoding='utf-8'))
    packages = {item['path']: item for item in manifest['packages']}
    for name, item in packages.items():
        path = safe_path(args.archive, name)
        with path.open('rb') as stream:
            if path.stat().st_size != item['bytes'] or digest(stream) != item['sha256']:
                raise ValueError('Archive checksum mismatch: ' + name)
        print('Verified:', name, flush=True)
    if args.verify_only:
        return
    opened = {}
    try:
        for item in manifest['files']:
            name = item['archive']
            if name not in packages:
                raise ValueError('Unverified archive: ' + name)
            target = safe_path(args.target, item['path'])
            if target.exists():
                with target.open('rb') as stream:
                    if digest(stream) != item['sha256']:
                        raise FileExistsError('Refusing to overwrite different content: ' + str(target))
                continue
            if name not in opened:
                opened[name] = zipfile.ZipFile(safe_path(args.archive, name))
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.restore-partial')
            with temporary.open('xb') as output, opened[name].open(item['member']) as source:
                shutil.copyfileobj(source, output, 8 * 1024**2)
            with temporary.open('rb') as stream:
                if temporary.stat().st_size != item['bytes'] or digest(stream) != item['sha256']:
                    raise ValueError('Restored file checksum mismatch: ' + item['path'])
            temporary.rename(target)
        print('Restored and verified', len(manifest['files']), 'files.')
    finally:
        for archive in opened.values():
            archive.close()


if __name__ == '__main__':
    main()
