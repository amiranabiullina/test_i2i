"""Сравнение двух независимо полученных CSV."""
import argparse
import json
from pathlib import Path

from common import digest, write_json


def compare(first, second):
    left, right = digest(first), digest(second)
    return {'identical': left == right, 'first_sha256': left, 'second_sha256': right}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = compare(args.first, args.second)
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['identical'] else 1)
