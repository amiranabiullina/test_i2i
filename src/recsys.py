"""Кандидаты и признаки по событиям до T. Время задано в секундах."""
from __future__ import annotations
import runtime
import gc
import time
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.parquet as pq
HOUR = 3600
DAY = 86400
H6 = 6 * HOUR
NO_TS = np.iinfo(np.int32).max


def log(*args: object) -> None:
    print(time.strftime('%H:%M:%S'), *args, flush=True)


class Store:

    def __init__(self, work: str) -> None:
        t0 = time.time()
        hp = f'{work}/hist.parquet'
        self.uu = pq.read_table(hp, columns=['uu']).column(0).to_numpy()
        self.ii = pq.read_table(hp, columns=['ii']).column(0).to_numpy()
        self.ts = pq.read_table(hp, columns=['ts']).column(0).to_numpy()
        self.et = pq.read_table(hp, columns=['et']).column(0).to_numpy()
        self.g = pq.read_table(hp, columns=['g']).column(0).to_numpy()
        self.n = len(self.uu)
        it = pq.read_table(f'{work}/items.parquet', columns=['item_id', 'in_cat', 'grp', 'loc'])
        self.item_id = it.column('item_id').to_numpy()
        self.n_items = len(self.item_id)
        self.n_cat = int(pc.sum(it.column('in_cat').cast('int64')).as_py())
        self.cat_grp = it.column('grp').to_numpy().astype(np.int32)
        self.cat_loc = it.column('loc').to_numpy()
        del it
        self.user_id = pq.read_table(
            f'{work}/users.parquet',
            columns=['user_id']).column(0).to_numpy()
        self.n_users = len(self.user_id)
        self.user_start = np.searchsorted(self.uu, np.arange(self.n_users + 1)).astype(np.int64)
        gr = pl.read_parquet(f'{work}/groups.parquet')
        self.n_groups = gr.height
        mc_codes = gr['microcat_id'].rank('dense').cast(pl.Int32) - 1
        self.grp_mc = np.zeros(self.n_groups, np.int32)
        self.grp_mc[gr['grp'].to_numpy()] = mc_codes.to_numpy()
        self.grp_valid = np.zeros(self.n_groups, bool)
        self.grp_valid[gr['grp'].to_numpy()] = (gr['region_id'].to_numpy(
        ) != -2147483648) & (gr['microcat_id'].to_numpy() != -2147483648)
        self.grp_size = np.bincount(
            self.cat_grp[:self.n_cat], minlength=self.n_groups).astype(np.float32)
        self.first_ts_all = np.full(self.n_items, NO_TS, np.int32)
        np.minimum.at(self.first_ts_all, self.ii, self.ts)
        log(
            f'store loaded: {
                self.n:,} events, {
                self.n_items:,} items ({
                self.n_cat:,} in catalog), {
                    self.n_users:,} users [{
                        time.time() - t0:.0f}s]')

    def map_users(self, user_ids: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.user_id, user_ids)
        assert np.all(self.user_id[np.minimum(idx, self.n_users - 1)] == user_ids), 'unknown user'
        return idx.astype(np.int32)

    def map_cat_items(self, item_ids: np.ndarray) -> np.ndarray:
        cat = self.item_id[:self.n_cat]
        idx = np.searchsorted(cat, item_ids)
        assert np.all(cat[np.minimum(idx, self.n_cat - 1)] == item_ids), 'anchor not in catalog'
        return idx.astype(np.int32)

    def user_event_index(self, users: np.ndarray) -> np.ndarray:
        users = np.unique(users)
        st = self.user_start[users]
        ln = self.user_start[users + 1] - st
        total = int(ln.sum())
        offs = np.repeat(st - (np.cumsum(ln) - ln), ln)
        return offs + np.arange(total, dtype=np.int64)


def fold_requests(S: Store, T: int) -> pl.DataFrame:
    m = (S.ts >= T - H6) & (S.ts < T) & (S.et == 0) & (S.ii < S.n_cat)
    idx = np.flatnonzero(m)
    anchor = S.ii[idx]
    df = pl.DataFrame({'uu': S.uu[idx], 'anchor': anchor,
                      'ats': S.ts[idx], 'grp': S.cat_grp[anchor]})
    req = df.sort(
        ['uu', 'grp', 'ats', 'anchor'],
        descending=[False, False, False, True],
        maintain_order=True).group_by(
        ['uu', 'grp'],
        maintain_order=True).agg(
        pl.col('anchor').last(),
        pl.col('ats').last())
    req = req.with_row_index('rid').with_columns(pl.col('rid').cast(pl.Int32))
    valid = getattr(S, 'grp_valid', None)
    return req.filter(pl.Series(valid[req['grp'].to_numpy()])) if valid is not None else req


def test_requests(S: Store, path: str) -> pl.DataFrame:
    r = pl.read_parquet(path)
    anchor = S.map_cat_items(r['anchor_item_id'].to_numpy())
    return pl.DataFrame(
        {
            'request_id': r['request_id'],
            'uu': S.map_users(
                r['user_id'].to_numpy()),
            'grp': S.cat_grp[anchor],
            'anchor': anchor,
            'ats': (
                r['anchor_view_offset_us'].to_numpy() //
                1000000).astype(
                    np.int32)}).with_row_index('rid').with_columns(
                        pl.col('rid').cast(
                            pl.Int32))


def fold_targets(S: Store, T: int, req: pl.DataFrame) -> pl.DataFrame:
    m = (S.et == 2) & (S.ts >= T) & (S.ts < T + DAY) & (S.ii < S.n_cat)
    idx = np.flatnonzero(m)
    ii = S.ii[idx]
    msg = pl.DataFrame({'uu': S.uu[idx], 'b': ii, 'grp': S.cat_grp[ii]}
                       ).unique(['uu', 'b'], maintain_order=True)
    t = msg.join(
        req.select(
            'rid', 'uu', 'grp', 'anchor'), on=[
            'uu', 'grp'], maintain_order='left_right').filter(
                pl.col('b') != pl.col('anchor'))
    users = t['uu'].unique(maintain_order=True).to_numpy()
    pidx = S.user_event_index(users)
    pidx = pidx[(S.et[pidx] == 2) & (S.ts[pidx] < T)]
    prev = pl.DataFrame({'uu': S.uu[pidx], 'b': S.ii[pidx]}).unique(maintain_order=True)
    t = t.join(prev, on=['uu', 'b'], how='anti', maintain_order='left_right')
    t = t.with_columns(existed=pl.Series(S.first_ts_all[t['b'].to_numpy()] < T))
    return t.select('rid', 'b', 'existed')


ITEM_FEATS = [
    'v_1h',
    'v_6h',
    'v_1d',
    'v_7d',
    'v_all',
    'm_1d',
    'm_7d',
    'm_all',
    'f_1d',
    'f_7d',
    'f_all',
    'pv_1d',
    'pm_3d',
    'first_age',
    'last_age',
    'users_all',
    'users_7d']


def item_stats(S: Store, T: int) -> dict[str, np.ndarray]:
    m = (S.ts < T) & (S.ii < S.n_cat)
    ii, ts, et = (S.ii[m], S.ts[m], S.et[m])
    users = S.uu[m]
    del m
    age = (T - ts).astype(np.float32)
    n = S.n_cat

    def bc(sel: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(
            ii[sel],
            weights=None if w is None else w[sel],
            minlength=n).astype(
            np.float32)
    st: dict[str, np.ndarray] = {}
    isv, ism, isf = (et == 0, et == 2, et == 1)
    st['v_1h'] = bc(isv & (age <= HOUR))
    st['v_6h'] = bc(isv & (age <= H6))
    st['v_1d'] = bc(isv & (age <= DAY))
    st['v_7d'] = bc(isv & (age <= 7 * DAY))
    st['v_all'] = bc(isv)
    st['m_1d'] = bc(ism & (age <= DAY))
    st['m_7d'] = bc(ism & (age <= 7 * DAY))
    st['m_all'] = bc(ism)
    st['f_1d'] = bc(isf & (age <= DAY))
    st['f_7d'] = bc(isf & (age <= 7 * DAY))
    st['f_all'] = bc(isf)
    st['pv_1d'] = bc(isv, np.exp(-age / DAY))
    st['pm_3d'] = bc(ism, np.exp(-age / (3 * DAY)))
    first = np.full(n, NO_TS, np.int32)
    np.minimum.at(first, ii, ts)
    last = np.full(n, -NO_TS, np.int32)
    np.maximum.at(last, ii, ts)
    has = first != NO_TS
    st['first_age'] = np.where(has, T - first, np.nan).astype(np.float32)
    st['last_age'] = np.where(has, T - last, np.nan).astype(np.float32)
    distinct = pl.DataFrame({'b': ii,
                             'uu': users,
                             'recent': age <= 7 * DAY}).group_by('b',
                                                                 maintain_order=True).agg(users_all=pl.col('uu').n_unique(),
                                                                                          users_7d=pl.col('uu').filter(pl.col('recent')).n_unique())
    for name in ['users_all', 'users_7d']:
        values = np.zeros(n, np.float32)
        values[distinct['b'].to_numpy()] = distinct[name].to_numpy()
        st[name] = values
    return st


def popular_lists(S: Store, st: dict[str, np.ndarray], n_loc: int = 30,
                  n_trend: int = 30, n_grp: int = 20) -> dict[str, pl.DataFrame]:
    score = st['pm_3d'] + 0.02 * st['pv_1d']
    act = np.flatnonzero(score > 0)
    df = pl.DataFrame({'b': act.astype(np.int32),
                       'grp': S.cat_grp[act],
                       'loc': S.cat_loc[act],
                       's': score[act],
                       'pv': st['pv_1d'][act]})
    srt = df.sort(['s', 'b'], descending=[True, False], maintain_order=True)
    pop = srt.group_by(
        ['grp', 'loc'],
        maintain_order=True).head(n_loc).with_columns(
        r_loc=pl.int_range(pl.len()).over(['grp', 'loc']).cast(pl.Float32)).select(
        'grp', 'loc', 'b', 'r_loc')
    grp = srt.group_by(
        'grp',
        maintain_order=True).head(n_grp).with_columns(
        r_grp=pl.int_range(
            pl.len()).over('grp').cast(
                pl.Float32)).select(
                    'grp',
                    'b',
        'r_grp')
    trend = df.filter(
        pl.col('pv') > 0).sort(
        [
            'pv', 'b'], descending=[
                True, False], maintain_order=True).group_by(
                    [
                        'grp', 'loc'], maintain_order=True).head(n_trend).with_columns(
                            r_trend=pl.int_range(
                                pl.len()).over(
                                    [
                                        'grp', 'loc']).cast(
                                            pl.Float32)).select(
                                                'grp', 'loc', 'b', 'r_trend')
    return {'pop': pop, 'trend': trend, 'grp': grp}


def covis(
        S: Store,
        T: int,
        anchors: np.ndarray,
        K: int = 30,
        W: int = 7 * DAY,
        tau: float = 7 * DAY,
        topn: int = 150,
        max_pairs: int = 20000000) -> pl.DataFrame:
    isq = np.zeros(S.n_items, bool)
    isq[anchors] = True
    pos = np.flatnonzero(isq[S.ii] & (S.ts < T))
    del isq
    nchunks = max(1, int(np.ceil(len(pos) * 2 * K / max_pairs)))
    chunk_of = S.ii[pos] % nchunks
    out = []
    for c in range(nchunks):
        p = pos[chunk_of == c]
        up, gp, tp, ip = (S.uu[p], S.g[p], S.ts[p], S.ii[p])
        gcat = S.cat_grp[ip]
        parts = []
        for off in [o for o in range(-K, K + 1) if o != 0]:
            nb = p + off
            ok = (nb >= 0) & (nb < S.n)
            nb = np.where(ok, nb, p)
            v = ok & (S.uu[nb] == up) & (S.g[nb] == gp)
            tn = S.ts[nb]
            v &= (tn < T) & (np.abs(tn - tp) <= W)
            ib = S.ii[nb]
            v &= (ib != ip) & (ib < S.n_cat)
            v &= S.cat_grp[ib] == gcat
            sel = np.flatnonzero(v)
            age = (T - np.maximum(tn[sel], tp[sel])).astype(np.float32)
            w = (np.exp(-age / tau) / np.sqrt(abs(off))).astype(np.float32)
            eb = S.et[nb[sel]]
            lag = np.abs(tn[sel] - tp[sel])
            parts.append(pl.DataFrame({'u': up[sel],
                                       'a': ip[sel],
                                       'b': ib[sel],
                                       'w': w,
                                       'eb': eb,
                                       'fwd': np.full(len(sel),
                                                      off > 0),
                                       'wm': w * (eb == 2),
                                       'wf': w * (eb == 1),
                                       'wh': w * (lag <= HOUR),
                                       'wd': w * (lag <= DAY)}))
        df = pl.concat(parts)
        del parts
        df = df.group_by(['u', 'a', 'b'], maintain_order=True).agg(pl.max('w'), pl.max(
            'eb'), pl.max('fwd'), pl.max('wm'), pl.max('wf'), pl.max('wh'), pl.max('wd'))
        agg = df.group_by(['a',
                           'b'],
                          maintain_order=True).agg(cv_w=pl.sum('w'),
                                                   cv_n=pl.len().cast(pl.Float32),
                                                   cv_m=(pl.col('eb') == 2).sum().cast(pl.Float32),
                                                   cv_f=(pl.col('eb') == 1).sum().cast(pl.Float32),
                                                   cv_fwd=pl.col('fwd').sum().cast(pl.Float32),
                                                   cv_msg_w=pl.sum('wm'),
                                                   cv_fav_w=pl.sum('wf'),
                                                   cv_short_w=pl.sum('wh'),
                                                   cv_day_w=pl.sum('wd'))
        del df
        agg = agg.sort(
            [
                'a',
                'cv_w',
                'b'],
            descending=[
                False,
                True,
                False],
            maintain_order=True).with_columns(
                a_cv_sum=pl.col('cv_w').sum().over('a'),
                a_cv_cnt=pl.len().over('a').cast(
                    pl.Float32),
            a_cv_msg_sum=pl.col('cv_msg_w').sum().over('a'),
            a_cv_fav_sum=pl.col('cv_fav_w').sum().over('a')).group_by(
            'a',
            maintain_order=True).head(topn).with_columns(
            cv_rank=pl.int_range(
                pl.len()).over('a').cast(
                pl.Int16))
        out.append(agg)
        gc.collect()
    return pl.concat(out)


def user_items(S: Store, T: int, users: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    idx = S.user_event_index(users)
    idx = idx[S.ts[idx] < T]
    ii = S.ii[idx]
    df = pl.DataFrame({'uu': S.uu[idx], 'b': ii, 'ts': S.ts[idx], 'et': S.et[idx]})
    ustat = df.group_by(
        'uu',
        maintain_order=True).agg(
        u_tot=pl.len().cast(
            pl.Float32),
        u_msgs=(
            pl.col('et') == 2).sum().cast(
            pl.Float32),
        u_ev_1d=(
            pl.col('ts') >= T -
            DAY).sum().cast(
            pl.Float32))
    df = df.filter(pl.col('b') < S.n_cat)
    ui = df.group_by(
        [
            'uu', 'b'], maintain_order=True).agg(
        u_n=pl.len().cast(
            pl.Float32), u_last=pl.max('ts'), u_fav=(
            pl.col('et') == 1).any(), u_msg=(
            pl.col('et') == 2).any(), u_views=(
            pl.col('et') == 0).sum().cast(
            pl.Float32), u_favs=(
            pl.col('et') == 1).sum().cast(
            pl.Float32), u_recent_views=(
            (pl.col('et') == 0) & (
                pl.col('ts') >= T - DAY)).sum().cast(
            pl.Float32), u_last_fav=pl.col('ts').filter(
            pl.col('et') == 1).max(), u_first_message=pl.col('ts').filter(
            pl.col('et') == 2).min())
    ui = ui.with_columns(grp=pl.Series(S.cat_grp[ui['b'].to_numpy()]))
    return (ui, ustat)


N_RECENT, N_ANCHOR, N_UC, N_HIST = (30, 150, 400, 50)
TAU_RECENT = 3 * DAY
FEATURES = ['cv_w',
            'cv_n',
            'cv_m',
            'cv_f',
            'cv_fwd',
            'cv_rank',
            'cv_share',
            'a_cv_sum',
            'a_cv_cnt',
            'uc_s',
            'uc_cnt',
            'uc_max',
            'uc_rank',
            'u_n',
            'u_last_age',
            'u_fav',
            'r_loc',
            'r_trend',
            'r_grp',
            'same_loc',
            'ats_age',
            'grp_size',
            'mc',
            'u_tot',
            'u_msgs',
            'u_ev_1d',
            'u_grp_items',
            'a_v_1d',
            'a_m_7d',
            'a_v_all',
            'conv_7d',
            'v_1d_rel',
            'pm_rel',
            'u_rank',
            'u_gap',
            'u_loc_share',
            'cv_cos',
            'uc_rel'] + ITEM_FEATS + ['cv_msg_w',
                                      'cv_fav_w',
                                      'cv_short_w',
                                      'cv_day_w',
                                      'cv_jaccard',
                                      'cv_success_share',
                                      'uc_intent_s',
                                      'uc_intent_rank',
                                      'uc_intent_rel',
                                      'u_views',
                                      'u_favs',
                                      'u_recent_views',
                                      'u_fav_age']
CAT_FEATURES = ['mc']


def generate(S: Store,
             T: int,
             req: pl.DataFrame,
             st: dict[str,
                      np.ndarray],
             lists: dict[str,
                         pl.DataFrame],
             extra_candidates: pl.DataFrame | None = None) -> pl.DataFrame:
    valid = getattr(S, 'grp_valid', None)
    if valid is not None:
        req = req.filter(pl.Series(valid[req['grp'].to_numpy()]))
    if req.is_empty():
        return pl.DataFrame(schema={'rid': pl.Int32, 'b': pl.Int32,
                            **{f: pl.Float32 for f in FEATURES}})
    base = req.select('rid', 'uu', 'grp', 'anchor', 'ats').with_columns(
        loc=pl.Series(S.cat_loc[req['anchor'].to_numpy()]))
    ui, ustat = user_items(S, T, base['uu'].unique(maintain_order=True).to_numpy())
    uig = ui.join(base.select('rid', 'uu', 'grp'), on=['uu', 'grp'], maintain_order='left_right')
    hist = uig.filter(~pl.col('u_msg')).sort(['rid', 'u_last', 'b'], descending=[
        False, True, False], maintain_order=True)
    hist = hist.with_columns(u_rank=pl.int_range(pl.len()).over('rid').cast(
        pl.Float32), bloc=pl.Series(S.cat_loc[hist['b'].to_numpy()]))
    recent = hist.group_by(
        'rid',
        maintain_order=True).head(N_RECENT).select(
        'rid',
        pl.col('b').alias('a'),
        'u_last').with_columns(
            strength=pl.lit(1.0))
    favorites = uig.filter(
        pl.col('u_fav')).sort(
        [
            'u_last', 'b'], descending=[
                True, False], maintain_order=True).group_by(
                    'rid', maintain_order=True).head(10).select(
                        'rid', pl.col('b').alias('a'), 'u_last').with_columns(
                            strength=pl.lit(2.0))
    messages = uig.filter(
        pl.col('u_msg')).sort(
        ['u_first_message', 'b'],
        descending=[True, False],
        maintain_order=True).group_by(
        'rid', maintain_order=True).head(5).select(
        'rid', pl.col('b').alias('a'),
        pl.col('u_first_message').alias('u_last')).with_columns(
        strength=pl.lit(3.0))
    recent = pl.concat([recent, favorites, messages]).group_by(
        ['rid', 'a'], maintain_order=True).agg(pl.max('u_last'), pl.max('strength'))
    q = np.unique(np.concatenate([base['anchor'].to_numpy(), recent['a'].to_numpy()]))
    cv = covis(S, T, q, topn=N_ANCHOR)
    uc = recent.with_columns(
        rw=np.exp(-(T - pl.col('u_last')).cast(pl.Float32) / TAU_RECENT)).join(
        cv.select(
            'a', 'b', 'cv_w', 'a_cv_sum', 'cv_msg_w', 'cv_fav_w', 'a_cv_msg_sum', 'a_cv_fav_sum'),
        on='a', maintain_order='left_right').with_columns(
        sh=pl.col('cv_w') / pl.col('a_cv_sum'),
        intent_sh=(pl.col('cv_w') + 3 * pl.col('cv_msg_w') + pl.col('cv_fav_w')) /
        (pl.col('a_cv_sum') + 3 * pl.col('a_cv_msg_sum') + pl.col('a_cv_fav_sum'))).group_by(
        ['rid', 'b'],
        maintain_order=True).agg(
        uc_s=(pl.col('sh') * pl.col('rw') * pl.col('strength')).sum(),
        uc_intent_s=(pl.col('intent_sh') * pl.col('rw') * pl.col('strength')).sum(),
        uc_cnt=pl.len().cast(pl.Float32),
        uc_max=pl.max('sh')).sort(
        ['rid', 'b'],
        maintain_order=True).with_columns(
        uc_rank=pl.col('uc_s').rank('ordinal', descending=True).over('rid').cast(pl.Float32),
        uc_intent_rank=pl.col('uc_intent_s').rank('ordinal', descending=True).over('rid').cast(
            pl.Float32))
    del recent
    c_anchor = base.select(
        'rid',
        'anchor').join(
        cv,
        left_on='anchor',
        right_on='a',
        maintain_order='left_right').select(
            'rid',
        'b')
    c_uc = uc.filter(
        (pl.col('uc_rank') <= N_UC) | (
            pl.col('uc_intent_rank') <= 200)).select(
        'rid', 'b')
    c_hist = hist.group_by('rid', maintain_order=True).head(N_HIST).select('rid', 'b')
    c_pop = base.join(
        lists['pop'], on=[
            'grp', 'loc'], maintain_order='left_right').select(
        'rid', 'b')
    c_trend = base.join(
        lists['trend'], on=[
            'grp', 'loc'], maintain_order='left_right').select(
        'rid', 'b')
    c_grp = base.join(lists['grp'], on='grp', maintain_order='left_right').select('rid', 'b')
    cand = pl.concat([c_anchor, c_uc, c_hist, c_pop, c_trend, c_grp]
                     ).unique(['rid', 'b'], maintain_order=True)
    if extra_candidates is not None:
        extra = extra_candidates.select('rid', 'b').cast({'rid': pl.Int32, 'b': pl.Int32})
        extra = extra.filter(
            (pl.col('b') >= 0) & (
                pl.col('b') < S.n_cat)).join(
            base.select(
                'rid',
                'grp'),
            on='rid',
            maintain_order='left_right')
        extra = extra.filter(
            pl.Series(S.cat_grp[extra['b'].to_numpy()]) == extra['grp']).select('rid', 'b')
        cand = pl.concat([cand, extra]).unique(['rid', 'b'], maintain_order=True)
    del c_anchor, c_uc, c_hist, c_pop, c_trend, c_grp
    cand = cand.join(
        base,
        on='rid',
        maintain_order='left_right').filter(
        pl.col('b') != pl.col('anchor'))
    cand = cand.join(
        ui.filter(
            pl.col('u_msg')).select(
            'uu', 'b'), on=[
                'uu', 'b'], how='anti', maintain_order='left_right')
    cand = cand.join(
        cv.drop(
            'a_cv_sum', 'a_cv_cnt'), left_on=[
            'anchor', 'b'], right_on=[
                'a', 'b'], how='left', maintain_order='left_right')
    asum = cv.group_by('a', maintain_order=True).agg(pl.first('a_cv_sum'), pl.first('a_cv_cnt'))
    cand = cand.join(asum, left_on='anchor', right_on='a', how='left', maintain_order='left_right')
    del cv, asum
    cand = cand.join(uc, on=['rid', 'b'], how='left', maintain_order='left_right')
    del uc
    cand = cand.join(
        ui.select(
            'uu', 'b', 'u_n', 'u_last', 'u_fav', 'u_views', 'u_favs', 'u_recent_views',
            'u_last_fav'),
        on=['uu', 'b'],
        how='left', maintain_order='left_right')
    cand = cand.join(
        hist.group_by(
            'rid',
            maintain_order=True).agg(
            u_grp_items=pl.len().cast(
                pl.Float32)),
        on='rid',
        how='left',
        maintain_order='left_right')
    cand = cand.join(hist.select('rid', 'b', 'u_rank'), on=[
                     'rid', 'b'], how='left', maintain_order='left_right')
    loc_cnt = hist.group_by(['rid', 'bloc'], maintain_order=True).agg(
        u_loc_n=pl.len().cast(pl.Float32))
    cand = cand.join(ustat, on='uu', how='left', maintain_order='left_right')
    cand = cand.join(lists['pop'], on=['grp', 'loc', 'b'], how='left', maintain_order='left_right')
    cand = cand.join(lists['trend'], on=['grp', 'loc', 'b'],
                     how='left', maintain_order='left_right')
    cand = cand.join(lists['grp'], on=['grp', 'b'], how='left', maintain_order='left_right')
    del ui, uig, hist
    b = cand['b'].to_numpy()
    a = cand['anchor'].to_numpy()
    grp = cand['grp'].to_numpy()
    cols = {f: pl.Series(f, st[f][b]) for f in ITEM_FEATS}
    cols['same_loc'] = pl.Series('same_loc', (S.cat_loc[b] == S.cat_loc[a]).astype(np.float32))
    cols['grp_size'] = pl.Series('grp_size', S.grp_size[grp])
    cols['mc'] = pl.Series('mc', S.grp_mc[grp])
    cols['a_v_1d'] = pl.Series('a_v_1d', st['v_1d'][a])
    cols['a_m_7d'] = pl.Series('a_m_7d', st['m_7d'][a])
    cols['a_v_all'] = pl.Series('a_v_all', st['v_all'][a])
    cols['bloc'] = pl.Series('bloc', S.cat_loc[b])
    cols['a_users'] = pl.Series('a_users', st['users_all'][a])
    cand = cand.with_columns(**cols)
    cand = cand.join(loc_cnt, on=['rid', 'bloc'], how='left', maintain_order='left_right')
    del loc_cnt
    cand = cand.with_columns(
        u_gap=(pl.col('ats') - pl.col('u_last')).cast(pl.Float32),
        u_loc_share=pl.col('u_loc_n').fill_null(0) / pl.col('u_grp_items'),
        cv_cos=pl.col('cv_n') / ((pl.col('v_all') + 1.0) * (pl.col('a_v_all') + 1.0)).sqrt(),
        uc_rel=pl.col('uc_s') / pl.col('uc_s').max().over('rid'),
        uc_intent_rel=pl.col('uc_intent_s') / pl.col('uc_intent_s').max().over('rid'),
        cv_jaccard=pl.col('cv_n') / (pl.col('users_all') + pl.col('a_users') - pl.col('cv_n')).clip(
            lower_bound=1.0),
        cv_success_share=(3 * pl.col('cv_msg_w') + pl.col('cv_fav_w')) / (pl.col('cv_w') + 1e-06),
        u_fav_age=(T - pl.col('u_last_fav')).cast(pl.Float32))
    cand = cand.with_columns(cv_share=pl.col('cv_w') / pl.col('a_cv_sum'),
                             u_last_age=(T - pl.col('u_last')).cast(pl.Float32),
                             ats_age=(T - pl.col('ats')).cast(pl.Float32),
                             u_fav=pl.col('u_fav').cast(pl.Float32),
                             cv_rank=pl.col('cv_rank').cast(pl.Float32),
                             conv_7d=pl.col('m_7d') / (pl.col('v_7d') + 5.0),
                             v_1d_rel=pl.col('v_1d') / (pl.col('v_1d').max().over('rid') + 1.0),
                             pm_rel=pl.col('pm_3d') / (pl.col('pm_3d').max().over('rid') + 0.001))
    return cand.select(['rid', 'b'] + FEATURES)
