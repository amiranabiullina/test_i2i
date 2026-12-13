"""Признаки интереса на нескольких временных окнах."""
import runtime
import numpy as np
import polars as pl
from intent_graph import sources_and_history
from recsys import Store, DAY, HOUR, covis, log
SCORES = [
    'short_hour',
    'short_6h',
    'short_day',
    'short_hour_intent',
    'short_6h_intent',
    'short_last']
FEATURES = SCORES + [s + suffix for s in SCORES for suffix in ['_rank', '_rel']]


def compute(S, T, req):
    sources, hist = sources_and_history(S, T, req)
    cv = covis(S, T, sources, topn=150)
    recent = hist.with_columns(
        order=pl.col('u_last').rank(
            'ordinal',
            descending=True).over('rid').cast(
            pl.Float32),
        age=(
            T -
            pl.col('u_last')).cast(
            pl.Float32))
    matched = recent.join(
        cv.select(
            'a',
            'b',
            'cv_w',
            'a_cv_sum',
            'cv_msg_w',
            'cv_fav_w',
            'a_cv_msg_sum',
            'a_cv_fav_sum'),
        on='a',
        maintain_order='left_right')
    matched = matched.with_columns(sh=pl.col('cv_w') /
                                   (pl.col('a_cv_sum') +
                                    1e-08), ih=(pl.col('cv_w') +
                                                3 *
                                                pl.col('cv_msg_w') +
                                                pl.col('cv_fav_w')) /
                                   (pl.col('a_cv_sum') +
                                    3 *
                                    pl.col('a_cv_msg_sum') +
                                    pl.col('a_cv_fav_sum') +
                                    1e-08))
    scored = matched.group_by(
        ['rid', 'b'],
        maintain_order=True).agg(
        short_hour=(pl.col('sh') * np.exp(-pl.col('age') / HOUR)).sum(),
        short_6h=(pl.col('sh') * np.exp(-pl.col('age') / (6 * HOUR))).sum(),
        short_day=(pl.col('sh') * np.exp(-pl.col('age') / DAY)).sum(),
        short_hour_intent=(pl.col('ih') * np.exp(-pl.col('age') / HOUR)).sum(),
        short_6h_intent=(pl.col('ih') * np.exp(-pl.col('age') / (6 * HOUR))).sum(),
        short_last=(pl.col('sh') / pl.col('order') ** 2).sum())
    scored = scored.sort(
        ['rid', 'b'],
        maintain_order=True).with_columns(
        **
        {s + '_rank': pl.col(s).rank('ordinal', descending=True).over('rid').cast(pl.Float32)
         for s in SCORES},
        **{s + '_rel': pl.col(s) / (pl.col(s).max().over('rid') + 1e-20) for s in SCORES})
    return scored
