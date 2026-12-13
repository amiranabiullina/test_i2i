import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from common import ROOT, digest
import features
from helpers import store
from predict import load_models, make_chunks
import recsys as core


class ReproducibilityTests(unittest.TestCase):
    def test_model_and_confirmed_answer_hashes(self):
        manifest = json.loads((ROOT / 'models/manifest.json').read_text())
        self.assertEqual(digest(ROOT / manifest['confirmed_answer']), manifest['answer_sha256'])
        self.assertEqual(len(load_models(ROOT / 'models')), 3)

    def feature_frame(self, future):
        s = store(future)
        if future:
            rows = list(zip(s.uu, s.ii, s.ts, s.et)) + [(0, 3, 0, 2)]
            data = np.array(sorted(rows, key=lambda x: (x[0], x[2], x[3], x[1])), np.int32)
            s.uu, s.ii, s.ts, s.et = data.T
            s.g = np.zeros(len(data), np.int16)
            s.n = len(data)
        req = pl.DataFrame({'rid': [0], 'uu': [0], 'grp': [0], 'anchor': [0], 'ats': [-30]},
                           schema={c: pl.Int32 for c in ['rid', 'uu', 'grp', 'anchor', 'ats']})
        stats = core.item_stats(s, 0)
        with tempfile.TemporaryDirectory() as folder:
            pl.DataFrame({'uu': s.uu, 'ii': s.ii, 'g': s.g, 'ts': s.ts, 'et': s.et}
                         ).write_parquet(Path(folder) / 'hist.parquet')
            context = features.prepare_context(s, folder, 0, req)
            result = features.generate(s, 0, req, stats, core.popular_lists(s, stats), context)
        return result.with_columns(cutoff_phase=pl.lit(0, pl.Int32)).sort(['rid', 'b'])

    def test_all_features_and_actual_models_ignore_future(self):
        before, after = self.feature_frame(False), self.feature_frame(True)
        assert_frame_equal(before, after)
        models = load_models(ROOT / 'models')
        scores = []
        for frame in [before, after]:
            total = np.zeros(len(frame))
            for weight, model in models:
                self.assertFalse(set(model.feature_name()) & {'label', 'existed', 'n_t', 'T'})
                total += weight * model.predict(frame.select(model.feature_name()
                                                             ).to_numpy().astype(np.float32), num_threads=1)
            scores.append(total)
        np.testing.assert_array_equal(*scores)

    def test_tied_history_is_stable_across_processes(self):
        code = '''import json, numpy as np, polars as pl
from helpers import store
import recsys as c
s=store();a=np.array([(0,0,-5,0),(0,1,-20,0),(0,2,-20,1),(1,0,-100,0),(1,1,-90,0),(1,2,-80,2)],np.int32)
s.uu,s.ii,s.ts,s.et=a.T;s.g=np.zeros(len(a),np.int16);s.n=len(a)
q=pl.DataFrame({'rid':[0],'uu':[0],'grp':[0],'anchor':[0],'ats':[-5]},schema={k:pl.Int32 for k in ['rid','uu','grp','anchor','ats']})
st=c.item_stats(s,0);f=c.generate(s,0,q,st,c.popular_lists(s,st)).sort('b')
print(f.write_json())'''
        outputs = [subprocess.check_output(
            [sys.executable, '-c', code], text=True) for _ in range(3)]
        self.assertEqual(len(set(outputs)), 1)

    def test_chunking_covers_every_request_once(self):
        req = pl.DataFrame({'rid': list(range(9)), 'grp': [0, 0, 1, 1, 1, 1, 1, 2, 2]})
        chunks = make_chunks(req, 3)
        self.assertEqual(sorted(np.concatenate(chunks).tolist()), list(range(9)))
        self.assertTrue(all(len(chunk) <= 3 for chunk in chunks))
