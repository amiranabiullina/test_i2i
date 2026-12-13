import unittest

import lightgbm as lgb
import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

import recsys as core
from folds import training_grid
from helpers import store
from metrics import IDCG, query_metrics, query_weights


class CoreTests(unittest.TestCase):
    def request(self):
        return pl.DataFrame({'rid': [0], 'uu': [0], 'grp': [0], 'anchor': [0], 'ats': [-30]},
                            schema={c: pl.Int32 for c in ['rid', 'uu', 'grp', 'anchor', 'ats']})

    def test_future_does_not_change_statistics(self):
        for key, value in core.item_stats(store(), 0).items():
            np.testing.assert_equal(value, core.item_stats(store(True), 0)[key])
        left = core.covis(store(), 0, np.array([0, 1])).sort(['a', 'b'])
        right = core.covis(store(True), 0, np.array([0, 1])).sort(['a', 'b'])
        assert_frame_equal(left, right)

    def test_anchor_and_previous_contact_are_excluded(self):
        s = store()
        stats = core.item_stats(s, 0)
        frame = core.generate(s, 0, self.request(), stats, core.popular_lists(s, stats))
        self.assertNotIn(0, frame['b'].to_list())
        self.assertNotIn(1, frame['b'].to_list())
        self.assertIn(2, frame['b'].to_list())

    def test_unknown_region_does_not_get_another_group(self):
        s = store()
        s.grp_valid = np.array([False])
        stats = core.item_stats(s, 0)
        self.assertEqual(len(core.generate(s, 0, self.request(),
                         stats, core.popular_lists(s, stats))), 0)

    def test_full_truth_includes_missing_targets_and_queries(self):
        frame = pl.DataFrame({'rid': [1, 1, 2, 2, 2], 'b': [
                             10, 11, 20, 21, 22], 'label': [1, 0, 1, 0, 1]})
        targets = pl.DataFrame({'rid': [1, 2, 3], 'n_t': [1, 4, 2]})
        result = query_metrics(frame, np.array([2., 0., 3., 2., 1.]), targets)
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result['ndcg10'].mean(), (1 + 1.5 / IDCG[4]) / 3)
        self.assertEqual(result.filter(pl.col('rid') == 3)['ndcg10'].item(), 0)

    def test_weighted_native_metric_matches_full_truth(self):
        frame = pl.DataFrame({'rid': [1, 1, 2, 2, 2], 'label': [1, 0, 1, 0, 1]})
        targets = pl.DataFrame({'rid': [3, 2, 1], 'n_t': [2, 4, 1]})
        weights = query_weights(frame, targets)
        groups = np.array([2, 3])
        x = np.zeros((5, 1))
        kwargs = dict(label=frame['label'].to_numpy(), group=groups, weight=np.repeat(
            weights, groups), init_score=np.array([2., 0., 3., 2., 1.]))
        train = lgb.Dataset(x, **kwargs)
        valid = lgb.Dataset(x, reference=train, **kwargs)
        history = {}
        lgb.train({'objective': 'lambdarank',
                   'metric': 'ndcg',
                   'eval_at': [10],
                   'verbosity': -1,
                   'min_data_in_leaf': 100,
                   'min_data_in_bin': 1,
                   'num_threads': 1},
                  train,
                  num_boost_round=1,
                  valid_sets=[valid],
                  callbacks=[lgb.record_evaluation(history)])
        actual = history['valid_0']['ndcg@10'][0] * float(weights.sum()) / len(targets)
        self.assertAlmostEqual(actual, (1 + 1.5 / IDCG[4]) / 3, places=6)

    def test_training_windows_end_before_validation(self):
        for day in [None, 1, 2]:
            days, quarters = training_grid(day)
            boundary = 0 if day is None else -day * core.DAY
            ends = [-d * core.DAY + core.DAY for d in days] + \
                [-q * (core.DAY // 4) + core.DAY for q in quarters]
            self.assertLessEqual(max(ends), boundary)
        self.assertIn(9, training_grid(1)[1])
        self.assertNotIn(9, training_grid(2)[1])
