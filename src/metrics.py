"""Полные знаменатели NDCG и Recall, включая цели вне пула."""
import runtime
import numpy as np
import polars as pl

IDCG = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]


def query_weights(frame, targets):
    counts = frame.group_by('rid', maintain_order=True).agg(found=pl.col('label').sum())
    totals = counts.join(targets, on='rid', how='left', maintain_order='left')
    if totals['n_t'].null_count() or (totals['found'] > totals['n_t']).any():
        raise ValueError('Не совпали цели и обучающие группы')
    return (IDCG[np.minimum(totals['found'].to_numpy(), 10)] /
            IDCG[np.minimum(totals['n_t'].to_numpy(), 10)]).astype(np.float32)


def query_metrics(frame, score, targets):
    ranked = frame.select('rid', 'b', 'label').with_columns(score=pl.Series(score)).sort(
        ['rid', 'score', 'b'], descending=[False, True, False]).with_columns(
        rank=pl.int_range(pl.len()).over('rid') + 1)
    hits = ranked.filter(pl.col('label') == 1)
    counts = hits.group_by('rid').agg(
        dcg=(1 / (pl.col('rank').cast(pl.Float64) + 1).log(2)).filter(pl.col('rank') <= 10).sum(),
        h10=(pl.col('rank') <= 10).sum(), h100=(pl.col('rank') <= 100).sum())
    result = targets.join(counts, on='rid', how='left').fill_null(0)
    total = result['n_t'].to_numpy()
    if np.any(total <= 0):
        raise ValueError('В условной метрике должны остаться запросы с непустыми целями')
    return result.with_columns(
        ndcg10=pl.Series(result['dcg'].to_numpy() / IDCG[np.minimum(total, 10)]),
        recall10=pl.Series(result['h10'].to_numpy() / total),
        recall100=pl.Series(result['h100'].to_numpy() / total))
