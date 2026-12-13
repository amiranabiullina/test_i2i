"""Признаки выбранного контактно-сессионного ранжировщика."""
import runtime
import polars as pl

import recsys as core
from intent_graph import EXTRA_FEATURES, augment, graph, history_scores, sources_and_history, temporal
from session_signal import FEATURES as SESSION_FEATURES, compute as session_compute, prefix
from short_signal import FEATURES as SHORT_FEATURES, compute as short_compute

DERIVED = ['cv_forward_share', 'cv_message_share', 'recent_view_share', 'recent_fav_conversion',
           'recent_message_conversion', 'view_acceleration', 'intent_acceleration']
CONTACT_FEATURES = core.FEATURES + EXTRA_FEATURES + DERIVED + SESSION_FEATURES + SHORT_FEATURES
DENSE_FEATURES = core.FEATURES + ['cutoff_phase']


def derived(frame):
    return frame.with_columns(
        cv_forward_share=pl.col('cv_fwd') / (pl.col('cv_n') + 1),
        cv_message_share=pl.col('cv_m') / (pl.col('cv_n') + 1),
        recent_view_share=pl.col('v_6h') / (pl.col('v_7d') + 1),
        recent_fav_conversion=pl.col('f_7d') / (pl.col('v_7d') + 5),
        recent_message_conversion=pl.col('m_all') / (pl.col('v_all') + 10),
        view_acceleration=pl.col('v_1h') / (pl.col('v_1d') + 1),
        intent_acceleration=(pl.col('m_1d') + pl.col('f_1d') * .3) /
        (pl.col('m_7d') + pl.col('f_7d') * .3 + 1),)


def prepare_context(store, work, cutoff, requests):
    sources, history = sources_and_history(store, cutoff, requests)
    edges = graph(store, cutoff, sources)
    session = session_compute(work, cutoff, prefix(store, cutoff, requests))
    return history, edges, session


def generate(store, cutoff, requests, stats, popular, context):
    history, edges, session = context
    history = history.filter(pl.col('rid').is_in(requests['rid'].implode()))
    hs = history_scores(history, edges)
    extra = pl.concat([hs.filter(pl.col('h_ig_rank') <= 150).select('rid', 'b'), requests.select(
        'rid', 'anchor').join(edges, left_on='anchor', right_on='a').select('rid', 'b'), ]).unique()
    candidates = core.generate(store, cutoff, requests, stats, popular, extra_candidates=extra)
    candidates = augment(
        store,
        cutoff,
        requests,
        candidates,
        edges,
        hs,
        temporal(
            store,
            cutoff,
            requests))
    candidates = derived(candidates)
    candidates = candidates.join(session, on=['rid', 'b'], how='left')
    candidates = candidates.join(
        short_compute(
            store, cutoff, requests), on=[
            'rid', 'b'], how='left')
    return candidates
