import unittest
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import recsys
from intent_graph import graph, temporal
from helpers import store
from session_signal import compute, prefix, prefix_from_files
from short_signal import compute as short_compute


class IntentGraphTests(unittest.TestCase):

    def request(self):
        return pl.DataFrame(
            {'rid': [0],
             'uu': [0],
             'grp': [0],
             'anchor': [0],
             'ats': [-25]},
            schema={c: pl.Int32 for c in ['rid', 'uu', 'grp', 'anchor', 'ats']})

    def test_graph_ignores_future_contacts_and_views(self):
        before = graph(store(), 0, np.array([0, 1, 2, 3]))
        after = graph(store(True), 0, np.array([0, 1, 2, 3]))
        assert_frame_equal(before.sort(['a', 'b']), after.sort(['a', 'b']))
        self.assertEqual(
            before.filter(
                (pl.col('a') == 0) & (
                    pl.col('b') == 2))['ig_count'].item(),
            1)

    def test_temporal_features_ignore_future(self):
        a = temporal(store(), 0, self.request()).sort(['rid', 'b'])
        b = temporal(store(True), 0, self.request()).sort(['rid', 'b'])
        assert_frame_equal(a, b)
        self.assertNotIn(2, a['b'].to_list())
        self.assertEqual(a.filter(pl.col('b') == 0)['t_after_anchor'].item(), 0)

    def test_short_profiles_ignore_future(self):
        a = short_compute(store(), 0, self.request()).sort(['rid', 'b'])
        b = short_compute(store(True), 0, self.request()).sort(['rid', 'b'])
        assert_frame_equal(a, b)

    def test_external_candidates_obey_catalogue_group_and_blocks(self):
        s = store()
        s.cat_grp[3] = 1
        stats = recsys.item_stats(s, 0)
        extra = pl.DataFrame({'rid': [0] * 6, 'b': [-1, 0, 1, 2, 3, 100]})
        c = recsys.generate(
            s, 0, self.request(), stats, recsys.popular_lists(
                s, stats), extra_candidates=extra)
        self.assertEqual(c['b'].to_list(), [2])

    def test_session_neighbors_ignore_future_and_current_user(self):
        outputs = []
        for future in [False, True]:
            s = store(future)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                pl.DataFrame({'uu': s.uu, 'ii': s.ii, 'g': s.g, 'ts': s.ts,
                             'et': s.et}).write_parquet(path / 'hist.parquet')
                pl.DataFrame({'ii': np.arange(s.n_cat, dtype=np.int32), 'grp': s.cat_grp, 'in_cat': [
                             True] * s.n_cat}).write_parquet(path / 'items.parquet')
                assert_frame_equal(prefix(s, 0, self.request()).sort(['rid', 'a']), prefix_from_files(
                    path, 0, self.request()).sort(['rid', 'a']), check_dtypes=False)
                outputs.append(compute(path, 0, prefix(s, 0, self.request())).sort(['rid', 'b']))
        assert_frame_equal(outputs[0], outputs[1])
        self.assertIn(2, outputs[0]['b'].to_list())
        self.assertEqual(outputs[0].filter(pl.col('b') == 2)['sk_support'].item(), 1)


if __name__ == '__main__':
    unittest.main()
