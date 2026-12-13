"""Пакетный прогноз тремя сохранёнными моделями."""
import runtime
import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from common import ROOT, digest, write_json
import features
import recsys as core


def make_chunks(requests, size):
    ordered = requests.sort(['grp', 'rid'])
    grouped = ordered.group_by('grp', maintain_order=True).agg(pl.col('rid'))
    chunks, current, total = [], [], 0
    for rids in grouped['rid'].to_list():
        rids = np.asarray(rids, np.int32)
        if total + len(rids) > size and current:
            chunks.append(np.concatenate(current))
            current, total = [], 0
        if len(rids) > size:
            chunks.extend(rids[i:i + size] for i in range(0, len(rids), size))
            continue
        current.append(rids)
        total += len(rids)
    if current:
        chunks.append(np.concatenate(current))
    return chunks


def load_models(model_dir):
    manifest = json.loads((model_dir / 'manifest.json').read_text())
    entries = manifest['models']
    if len(entries) != 3 or not np.isclose(sum(m['weight'] for m in entries), 1):
        raise ValueError('Ожидалась смесь трёх моделей с суммой весов 1')
    result = []
    for entry in entries:
        path = model_dir / entry['file']
        if digest(path) != entry['sha256']:
            raise ValueError('Не совпал SHA-256 модели: ' + entry['name'])
        result.append((entry['weight'], lgb.Booster(model_file=str(path))))
    return result


def predict(work, requests_path, model_dir, output, chunk_size=2500, limit=None):
    if output.resolve() == (ROOT / 'submission/answer.csv').resolve():
        raise ValueError('Проверенный answer.csv не перезаписывается; укажите другой --output')
    start = time.perf_counter()
    models = load_models(model_dir)
    store = core.Store(str(work))
    requests = core.test_requests(store, str(requests_path))
    if limit is not None:
        requests = requests.head(limit)
    stats = core.item_stats(store, 0)
    popular = core.popular_lists(store, stats)
    context = features.prepare_context(store, work, 0, requests)
    tops = []
    chunks = make_chunks(requests, chunk_size)
    for index, rids in enumerate(chunks):
        batch = requests.filter(pl.col('rid').is_in(pl.Series(rids).implode()))
        candidates = features.generate(store, 0, batch, stats, popular, context).with_columns(
            cutoff_phase=pl.lit(0, pl.Int32))
        if candidates.is_empty():
            continue
        score = np.zeros(len(candidates))
        for weight, model in models:
            score += weight * model.predict(
                candidates.select(
                    model.feature_name()).to_numpy().astype(
                    np.float32), num_threads=1)
        if not np.all(np.isfinite(score)):
            raise ValueError('В скоринге появились NaN или бесконечность')
        top = candidates.select(
            'rid', 'b').with_columns(
            score=pl.Series(score)).sort(
            ['rid', 'score', 'b'],
            descending=[False, True, False]).group_by(
            'rid', maintain_order=True).head(10)
        tops.append(top)
        core.log('чанк', index + 1, 'из', len(chunks), 'запросов', len(batch))
        del candidates, score
        gc.collect()
    if tops:
        top = pl.concat(tops).group_by('rid', maintain_order=True).agg(pl.col('b'))
        top = top.with_columns(item_ids=pl.col('b').map_elements(lambda items: ' '.join(
            map(str, store.item_id[items.to_numpy()])), return_dtype=pl.String))
        result = requests.select(
            'rid',
            'request_id').join(
            top.select(
                'rid',
                'item_ids'),
            on='rid',
            how='left')
    else:
        result = requests.select('rid', 'request_id').with_columns(item_ids=pl.lit(None, pl.String))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.sort('rid').select('request_id', 'item_ids').write_csv(output)
    write_json(output.with_suffix('.json'),
               {'rows': len(requests),
                'seconds': time.perf_counter() - start,
                'sha256': digest(output),
                'source_requests': requests_path.name,
                'stepik_ndcg10': None,
                'chunk_size': chunk_size,
                'note': 'Измеренный балл сохранённого ответа указан в models/manifest.json'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, default=ROOT / 'work')
    parser.add_argument('--requests', type=Path, default=ROOT / 'public_dataset/requests.parquet')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/answer.csv')
    parser.add_argument('--chunk-size', type=int, default=2500)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.chunk_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('Размер чанка и limit должны быть положительными')
    predict(args.work, args.requests, args.models, args.output, args.chunk_size, args.limit)
