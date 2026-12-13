"""Обучение зафиксированной конфигурации без нового подбора параметров."""
import runtime
import argparse
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from common import ROOT, digest, write_json
from features import CONTACT_FEATURES, DENSE_FEATURES
from folds import folder, training_grid
from metrics import query_metrics, query_weights
import recsys as core

PARAMS = {
    'objective': 'lambdarank',
    'metric': 'ndcg',
    'eval_at': [10],
    'lambdarank_truncation_level': 30,
    'learning_rate': .05,
    'num_leaves': 63,
    'min_data_in_leaf': 50,
    'feature_fraction': .8,
    'bagging_fraction': .8,
    'bagging_freq': 1,
    'lambda_l2': 1.,
    'verbose': -1,
    'num_threads': 1,
    'deterministic': True,
    'force_col_wise': True,
    'seed': 42}
ITERATIONS = {'base': (260, 286), 'dense': (427, 469), 'session_short': (229, 251)}
FEATURES = {'base': core.FEATURES, 'dense': DENSE_FEATURES, 'session_short': CONTACT_FEATURES}
WEIGHTS = {'base': .125, 'dense': .375, 'session_short': .5}


def load(work, kind, value, model, training):
    out = folder(work, kind, value)
    frame = pl.read_parquet(out / ('contact.parquet' if model ==
                            'session_short' else 'base.parquet'))
    targets = pl.read_parquet(out / 'targets.parquet')
    if training:
        present = frame.filter(pl.col('label') == 1)['rid'].unique()
        frame = frame.filter(pl.col('rid').is_in(present.implode()))
        seed = value + 42 if model == 'session_short' else value
        frame = frame.with_columns(_r=pl.int_range(pl.len()).shuffle(seed=seed).over('rid'))
        frame = frame.filter((pl.col('label') == 1) | (pl.col('_r') < 120)).drop('_r')
    if model == 'dense':
        frame = frame.with_columns(cutoff_phase=pl.lit(
            0 if kind == 'day' else (-value) % 4, pl.Int32))
    offset = value * 10_000_000 * (4 if kind == 'day' and model == 'dense' else 1)
    frame = frame.with_columns(rid=pl.col('rid').cast(pl.Int64) + offset).sort(['rid', 'b'])
    targets = targets.with_columns(rid=pl.col('rid').cast(pl.Int64) + offset)
    return frame, targets


def fit(work, out, validation_day=None):
    if out.resolve() == (ROOT / 'models').resolve():
        raise ValueError('Подтверждённые веса не перезаписываются. Нужна другая папка --out')
    out.mkdir(parents=True, exist_ok=True)
    days, quarters = training_grid(validation_day)
    entries = []
    for name in WEIGHTS:
        frames, weights = [], []
        grid = [('day', d) for d in days]
        if name == 'dense':
            grid += [('quarter', q) for q in quarters]
        for kind, value in grid:
            frame, targets = load(work, kind, value, name, True)
            weights.append(query_weights(frame, targets))
            frames.append(frame.select(['rid', 'b', 'label'] + FEATURES[name]))
        train = pl.concat(frames)
        del frames
        groups = train.group_by('rid', maintain_order=True).len()['len'].to_numpy()
        x = train.select(FEATURES[name]).to_numpy().astype(np.float32)
        y = train['label'].to_numpy()
        del train
        dataset = lgb.Dataset(
            x,
            label=y,
            group=groups,
            weight=np.repeat(
                np.concatenate(weights),
                groups),
            feature_name=FEATURES[name],
            categorical_feature=core.CAT_FEATURES + (
                ['cutoff_phase'] if name == 'dense' else []))
        count = ITERATIONS[name][int(validation_day is None)]
        model = lgb.train(PARAMS, dataset, num_boost_round=count)
        path = out / (name + '.txt')
        model.save_model(str(path))
        write_json(
            out / (name + '_training.json'),
            {'days': days, 'extra_quarters': quarters if name == 'dense' else [], 'iterations': count,
             'parameters': PARAMS, 'validation_day': validation_day, 'prediction_cutoff': 0
             if validation_day is None else -validation_day * core.DAY})
        if validation_day is not None:
            valid, targets = load(work, 'day', validation_day, name, False)
            score = model.predict(
                valid.select(
                    FEATURES[name]).to_numpy().astype(
                    np.float32),
                num_threads=1)
            detail = query_metrics(valid, score, targets)
            detail.write_parquet(out / (name + '_per_query.parquet'))
            write_json(out / (name + '_metrics.json'),
                       {k: float(detail[k].mean()) for k in ['ndcg10', 'recall10', 'recall100']})
        entries.append({'name': name,
                        'weight': WEIGHTS[name],
                        'file': path.name,
                        'sha256': digest(path)})
        del dataset, x, y, groups, model
        gc.collect()
    write_json(out / 'manifest.json',
               {'configuration': 'base_dense_session_short',
                'models': entries,
                'stepik_ndcg10': None,
                'validation_day': validation_day,
                'note': 'Новые веса не наследуют балл подтверждённого CSV'})
    if validation_day is not None:
        valid = pl.read_parquet(
            folder(
                work,
                'day',
                validation_day) /
            'contact.parquet').with_columns(
            cutoff_phase=pl.lit(
                0,
                pl.Int32))
        targets = pl.read_parquet(folder(work, 'day', validation_day) / 'targets.parquet')
        score = np.zeros(len(valid))
        for entry in entries:
            model = lgb.Booster(model_file=str(out / entry['file']))
            score += entry['weight'] * model.predict(
                valid.select(
                    model.feature_name()).to_numpy().astype(
                    np.float32), num_threads=1)
        detail = query_metrics(valid, score, targets)
        detail.write_parquet(out / 'blend_per_query.parquet')
        write_json(out / 'blend_metrics.json',
                   {k: float(detail[k].mean()) for k in ['ndcg10', 'recall10', 'recall100']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation-day', type=int, choices=[1, 2])
    args = parser.parse_args()
    fit(args.work, args.out, args.validation_day)
