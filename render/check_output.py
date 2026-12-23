"""Require a matching, non-dry-run Kaggle output before publishing any artifact."""
import hashlib
import json
import shutil
import sys
from pathlib import Path


def collect(directory, scene, destination):
    files = list(directory.rglob(scene + '_meta.json'))
    if len(files) != 1:
        raise ValueError(f'Expected exactly one metadata file for {scene}')
    meta = json.loads(files[0].read_text())
    video = files[0].with_name(scene + '.mp4')
    if meta['id'] != scene or meta['dry_run'] is not False:
        raise ValueError('Wrong scene or dry run')
    digest = hashlib.sha256()
    with video.open('rb') as handle:
        if handle.read(8)[4:] != b'ftyp':
            raise ValueError('Missing MP4 header')
        handle.seek(0)
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    if digest.hexdigest() != meta['output_sha256']:
        raise ValueError('Video hash does not match the render')
    destination.mkdir(parents=True, exist_ok=True)
    for path in (video, files[0]):
        shutil.copy2(path, destination / path.name)


if __name__ == '__main__':
    collect(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
