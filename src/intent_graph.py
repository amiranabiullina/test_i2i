"""Контактный граф и признаки истории до T."""
from __future__ import annotations
import runtime
import gc
import numpy as np
import polars as pl
from recsys import DAY, HOUR, Store, log, user_items
EDGE = [
    'ig_count',
    'ig_forward',
    'ig_backward',
    'ig_hour',
    'ig_day',
    'ig_weight',
    'ig_comessage',
    'ig_cofavorite']
EXTRA_FEATURES = ['a_' + c for c in EDGE] + ['a_ig_cos', 'a_ig_lift', 'a_ig_rank'] + ['h_' + c
                                                                                      for c in ['ig_count', 'ig_forward', 'ig_hour', 'ig_weight', 'ig_comessage']] + ['h_ig_max',
                                                                                                                                                                      'h_ig_support', 'h_ig_rank', 'h_ig_rel'] + ['t_views_hour', 't_views_6h', 't_views_day',
                                                                                                                                                                                                                  't_after_anchor', 't_before_anchor', 't_first_age', 't_last_view_age', 't_last_fav_age',
                                                                                                                                                                                                                  't_view_span', 't_group_hour', 't_group_6h', 't_view_fraction', 't_last_event_kind',
                                                                                                                                                                                                                  't_recent_rank', 't_distinct_days']


def graph(S: Store, T: int, sources: np.ndarray) -> pl.DataFrame:
    is_source = np.zeros(S.n_items, bool)
    is_source[sources] = True
    centers = np.flatnonzero((S.et == 2) & (S.ts < T) & (S.ts >= T - 28 * DAY) & (S.ii < S.n_cat))
    output = []
    for ci, p in enumerate(np.array_split(centers, max(1, (len(centers) + 39999) // 40000))):
        parts = []
        for offset in range(-100, 101):
            if offset == 0:
                continue
            n = p + offset
            ok = (n >= 0) & (n < S.n)
            n = np.clip(n, 0, S.n - 1)
            dt = S.ts[p] - S.ts[n]
            ok &= (S.uu[p] == S.uu[n]) & (S.g[p] == S.g[n]) & (S.ts[n] < T)
            ok &= (np.abs(dt) <= 3 * DAY) & (S.ii[p] != S.ii[n]) & is_source[S.ii[n]]
            selected = np.flatnonzero(ok)
            if not len(selected):
                continue
            pp, nn = (p[selected], n[selected])
            lag = dt[selected]
            a, b = (S.ii[nn], S.ii[pp])
            same = S.cat_grp[a] == S.cat_grp[b]
            pp, nn, lag, a, b = (pp[same], nn[same], lag[same], a[same], b[same])
            w = np.exp(-(T - S.ts[pp]).astype(np.float32) / (14 * DAY)) / \
                np.sqrt(1 + np.abs(lag).astype(np.float32) / HOUR)
            parts.append(
                pl.DataFrame(
                    {
                        'u': S.uu[pp], 'a': a, 'b': b, 'ig_forward': (
                            lag > 0).astype(
                            np.float32), 'ig_backward': (
                            lag < 0).astype(
                            np.float32), 'ig_hour': (
                                np.abs(lag) <= HOUR).astype(
                                    np.float32), 'ig_day': (
                                        np.abs(lag) <= DAY).astype(
                                            np.float32), 'ig_weight': w.astype(
                                                np.float32), 'ig_comessage': (
                                                    S.et[nn] == 2).astype(
                                                        np.float32), 'ig_cofavorite': (
                                                            S.et[nn] == 1).astype(
                                                                np.float32)}))
        if parts:
            output.append(pl.concat(parts).group_by(['u', 'a', 'b'], maintain_order=True).agg(
                [pl.col(c).max() for c in EDGE if c != 'ig_count']))
        del parts
        gc.collect()
        log('contact graph chunk', ci + 1, 'of', max(1, (len(centers) + 39999) // 40000))
    if output:
        edges = pl.concat(output).group_by(['u', 'a', 'b'], maintain_order=True).agg(
            [pl.col(c).max() for c in EDGE if c != 'ig_count'])
        del output
        edges = edges.group_by(['a', 'b'], maintain_order=True).agg(ig_count=pl.len().cast(
            pl.Float32), **{c: pl.col(c).sum() for c in EDGE if c != 'ig_count'})
        edges = edges.sort(['a', 'ig_weight', 'b'], descending=[False, True, False],
                           maintain_order=True).group_by('a', maintain_order=True).head(300)
        edges = edges.with_columns(a_ig_rank=pl.int_range(pl.len()).over('a').cast(pl.Float32))
    else:
        edges = pl.DataFrame(schema={'a': pl.Int32, 'b': pl.Int32, **
                             {c: pl.Float32 for c in EDGE}, 'a_ig_rank': pl.Float32})
    log('contact graph edges', len(edges))
    return edges


def sources_and_history(S: Store, T: int, requests: pl.DataFrame):
    ui, _ = user_items(S, T, requests['uu'].unique(maintain_order=True).to_numpy())
    history = ui.join(
        requests.select(
            'rid', 'uu', 'grp'), on=[
            'uu', 'grp'], maintain_order='left_right').sort(
                [
                    'rid', 'u_last', 'b'], descending=[
                        False, True, False], maintain_order=True).group_by(
                            'rid', maintain_order=True).head(30)
    history = history.select(
        'rid', pl.col('b').alias('a'),
        'u_last', 'u_fav', 'u_msg').with_columns(
        hw=np.exp(-(T - pl.col('u_last')).cast(pl.Float32) / (3 * DAY)) *
        (1 + pl.col('u_fav').cast(pl.Float32) + 2 * pl.col('u_msg').cast(pl.Float32)))
    sources = np.unique(np.r_[requests['anchor'].to_numpy(), history['a'].to_numpy()])
    return (sources, history)


def history_scores(history: pl.DataFrame, edges: pl.DataFrame) -> pl.DataFrame:
    cols = ['ig_count', 'ig_forward', 'ig_hour', 'ig_weight', 'ig_comessage']
    e = edges.with_columns(mass=pl.col('ig_count').sum().over('a'))
    matched = history.join(e, on='a', maintain_order='left_right').with_columns(
        z=pl.col('hw') / (pl.col('mass') + 1).sqrt())
    result = matched.group_by(
        ['rid', 'b'],
        maintain_order=True).agg(
        **{'h_' + c: (pl.col(c) * pl.col('z')).sum() for c in cols},
        h_ig_max=(pl.col('ig_weight') * pl.col('z')).max(),
        h_ig_support=pl.len().cast(pl.Float32))
    return result.sort(
        [
            'rid',
            'b'],
        maintain_order=True).with_columns(
            h_ig_rank=pl.col('h_ig_weight').rank(
                'ordinal',
                descending=True).over('rid').cast(
                    pl.Float32),
        h_ig_rel=pl.col('h_ig_weight') /
        pl.col('h_ig_weight').max().over('rid'))


def temporal(S: Store, T: int, req: pl.DataFrame) -> pl.DataFrame:
    idx = S.user_event_index(req['uu'].unique(maintain_order=True).to_numpy())
    idx = idx[(S.ts[idx] < T) & (S.ii[idx] < S.n_cat)]
    events = pl.DataFrame({'uu': S.uu[idx], 'b': S.ii[idx], 'ts': S.ts[idx], 'et': S.et[idx]})
    events = events.with_columns(grp=pl.Series(S.cat_grp[events['b'].to_numpy()]))
    events = events.join(req.select('rid', 'uu', 'grp', 'ats'), on=[
                         'uu', 'grp'], maintain_order='left_right')
    views = pl.col('et') == 0
    result = events.group_by(
        [
            'rid',
            'b'],
        maintain_order=True).agg(
            t_views_hour=(
                views & (
                    pl.col('ts') >= T -
                    HOUR)).sum().cast(
                        pl.Float32),
        t_views_6h=(
                views & (
                    pl.col('ts') >= T -
                    6 *
                    HOUR)).sum().cast(
                pl.Float32),
        t_views_day=(
                views & (
                    pl.col('ts') >= T -
                    DAY)).sum().cast(
                pl.Float32),
        t_after_anchor=(
                views & (
                    pl.col('ts') > pl.col('ats'))).sum().cast(
                pl.Float32),
        t_before_anchor=(
                views & (
                    pl.col('ts') <= pl.col('ats'))).sum().cast(
                pl.Float32),
        t_first_age=(
                T -
                pl.col('ts').min()).cast(
                pl.Float32),
        t_last_view_age=(
                T -
                pl.col('ts').filter(views).max()).cast(
                pl.Float32),
        t_last_fav_age=(
                T -
                pl.col('ts').filter(
                    pl.col('et') == 1).max()).cast(
                pl.Float32),
        t_view_span=(
                pl.col('ts').filter(views).max() -
                pl.col('ts').filter(views).min()).cast(
                pl.Float32),
        t_last_event_kind=pl.col('et').sort_by(
                [
                    'ts',
                    'et']).last().cast(
                pl.Float32),
        t_distinct_days=(
                pl.col('ts') //
                DAY).n_unique().cast(
                pl.Float32))
    totals = result.group_by(
        'rid',
        maintain_order=True).agg(
        t_group_hour=pl.col('t_views_hour').sum(),
        t_group_6h=pl.col('t_views_6h').sum())
    return result.sort(
        ['rid', 'b'],
        maintain_order=True).join(
        totals, on='rid', maintain_order='left_right').with_columns(
        t_view_fraction=pl.col('t_views_6h') / (pl.col('t_group_6h') + 1),
        t_recent_rank=pl.col('t_last_view_age').rank('ordinal').over('rid').cast(pl.Float32))


def augment(
        S: Store,
        T: int,
        req: pl.DataFrame,
        candidates: pl.DataFrame,
        edges: pl.DataFrame,
        hs: pl.DataFrame,
        time_features: pl.DataFrame) -> pl.DataFrame:
    out = candidates.join(req.select('rid', 'anchor'), on='rid', maintain_order='left_right')
    edge = edges.rename({c: 'a_' + c for c in EDGE})
    out = out.join(edge, left_on=['anchor', 'b'], right_on=['a', 'b'],
                   how='left', maintain_order='left_right').drop('anchor')
    out = out.join(hs, on=['rid', 'b'], how='left', maintain_order='left_right').join(
        time_features, on=['rid', 'b'], how='left', maintain_order='left_right')
    out = out.with_columns(a_ig_cos=pl.col('a_ig_count') /
                           ((pl.col('users_all') +
                             1) *
                            (pl.col('a_v_all') +
                             1)).sqrt(), a_ig_lift=pl.col('a_ig_count') /
                           (pl.col('m_all') +
                            1).sqrt())
    return out
