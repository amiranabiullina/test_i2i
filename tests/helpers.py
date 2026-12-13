from types import SimpleNamespace
import numpy as np


def store(extra_future=False):
    events = [(0, 0, -30, 0), (0, 1, -20, 1), (0, 1, -10, 2), (0, 2, 10, 2),
              (1, 0, -100, 0), (1, 1, -90, 0), (1, 2, -80, 2)]
    if extra_future:
        events += [(0, 3, 20, 1), (0, 2, 30, 0), (1, 3, 40, 2)]
    events = sorted(events, key=lambda e: (e[0], e[2], e[3], e[1]))
    a = np.asarray(events, np.int32)
    s = SimpleNamespace(
        uu=a[:, 0],
        ii=a[:, 1],
        ts=a[:, 2],
        et=a[:, 3],
        g=np.zeros(len(a),
                   np.int16),
        n=len(a),
        n_items=4, n_cat=4, cat_grp=np.zeros(4, np.int32),
        cat_loc=np.array([10, 10, 20, 20],
                         np.int32),
        grp_mc=np.array([0]),
        grp_size=np.array([4.],
                          np.float32))
    s.user_event_index = lambda users: np.flatnonzero(np.isin(s.uu, users))
    return s
