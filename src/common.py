"""Пути проекта и запись отчётов."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def snapshot_signature(work):
    work = Path(work)
    return {
        name: {
            'bytes': (
                work /
                name).stat().st_size,
            'mtime_ns': (
                work /
                name).stat().st_mtime_ns} for name in [
                    'hist.parquet',
                    'items.parquet',
                    'users.parquet',
            'groups.parquet']}
