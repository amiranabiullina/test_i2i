"""Временные срезы для трёх выбранных моделей."""
import runtime
import argparse
import gc
import json
from pathlib import Path

import polars as pl

from common import digest, snapshot_signature, write_json
import recsys as core
import features


def training_grid(validation_day=None):
    first = 1 if validation_day is None else validation_day + 1
    days = list(range(first, 10))
    quarters = [q for q in [5, 9, 13, 17, 21, 25, 29, 33] if q >= first * 4]
    boundary = 0 if validation_day is None else -validation_day * core.DAY
    ends = [-d * core.DAY + core.DAY for d in days] + \
        [-q * (core.DAY // 4) + core.DAY for q in quarters]
    if ends and max(ends) > boundary:
        raise ValueError('Обучающее окно пересекает валидацию')
    return days, quarters


def folder(work, kind, value):
    return Path(work) / 'folds' / f'{kind}_{value}'


def build_one(store, work, kind, value):
    out = folder(work, kind, value)
    cutoff = -value * (core.DAY if kind == 'day' else core.DAY // 4)
    signature = {'cutoff': cutoff, 'snapshot': snapshot_signature(work),
                 'code': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}}
    metadata = out / 'manifest.json'
    if metadata.exists() and json.loads(metadata.read_text()).get('signature') == signature:
        return
    out.mkdir(parents=True, exist_ok=True)
    requests = core.fold_requests(store, cutoff)
    truth = core.fold_targets(store, cutoff, requests)
    warm = truth.filter(pl.col('existed')).select('rid', 'b')
    selected = requests.filter(pl.col('rid').is_in(warm['rid'].unique().implode()))
    requests.write_parquet(out / 'queries.parquet')
    truth.write_parquet(out / 'truth.parquet')
    truth.group_by('rid').agg(n_t=pl.len()).write_parquet(out / 'targets.parquet')
    stats = core.item_stats(store, cutoff)
    popular = core.popular_lists(store, stats)
    base = core.generate(store, cutoff, selected, stats, popular)
    base = base.join(
        warm.with_columns(label=pl.lit(1, pl.Int8)),
        on=['rid', 'b'],
        how='left').with_columns(
        label=pl.col('label').fill_null(0)).sort(
        ['rid', 'b'])
    base.write_parquet(out / 'base.parquet')
    if kind == 'day':
        context = features.prepare_context(store, work, cutoff, selected)
        contact = features.generate(store, cutoff, selected, stats, popular, context)
        contact = contact.join(
            truth.select('rid', 'b').with_columns(label=pl.lit(1, pl.Int8)),
            on=['rid', 'b'],
            how='left').with_columns(
            label=pl.col('label').fill_null(0)).sort(
            ['rid', 'b'])
        contact.write_parquet(out / 'contact.parquet')
    write_json(metadata, {'signature': signature, 'queries': len(requests), 'target_pairs': len(
        truth), 'base_pairs': len(base), 'historical_catalogue_available': False})
    core.log('срез сохранён', kind, value)


def build(work, validation_day=None):
    days, quarters = training_grid(validation_day)
    if validation_day is not None:
        days = [validation_day] + days
    store = core.Store(str(work))
    for kind, values in [('day', days), ('quarter', quarters)]:
        for value in values:
            build_one(store, work, kind, value)
            gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--validation-day', type=int, choices=[1, 2])
    args = parser.parse_args()
    build(args.work, args.validation_day)
