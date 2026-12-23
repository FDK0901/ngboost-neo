"""Strong scaling over several GPUs, without Dask: every worker makes its share
of one synthetic data set and joins the group.

    python bench/scale_worker.py hub  WORKERS                       # prints a port, serves one session
    python bench/scale_worker.py work HOST PORT RANK WORKERS DEVICE [ROWS FEATURES ITERS [SHARE]]

SHARE is this worker's fraction of the rows (default: equal shares); GPUs of
different speed need shares in proportion to it.
"""
import sys
import time

import numpy as np

import ngboost_neo
from ngboost_neo import _core

if sys.argv[1] == "hub":
    hub = _core.Hub(int(sys.argv[2]))
    print(hub.port, flush=True)
    print(hub.join() or "session ended", flush=True)
    sys.exit()

host, port, rank, size, device = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
n, p, iters = (int(a) for a in (sys.argv[7:10] or [4_000_000, 20, 20]))
share = float(sys.argv[10]) if len(sys.argv) > 10 else 1 / size
rng = np.random.RandomState(rank)
rows = int(n * share)
X = rng.randn(rows, p)
y = X[:, 0] + (0.5 + np.abs(X[:, 1])) * rng.randn(rows)
kw = dict(verbose=False, tree_method="hist", device=device, random_state=0)
ngboost_neo.NGBRegressor(n_estimators=1, **kw).fit(X[:5000], y[:5000])  # start the device
m = ngboost_neo.NGBRegressor(n_estimators=iters, **kw)
m._collective = dict(host=host, port=port, rank=rank, size=size, row_seed=rank, init_params=np.array([0.0, 0.0]))
t = time.perf_counter()
m.fit(X, y)
wall = time.perf_counter() - t
r = m._state().report
s = r["seconds"]
print(f"rank {rank}/{size} {r['device']} on_device={r['on_device']} rows={rows} loop {sum(s.values()):.2f} s "
      f"(trees {s['trees']:.2f}, line search {s['line_search']:.2f})  wall {wall:.2f} s  loss {m.evals_result['train']['LOGSCORE'][-1]:.6f}")
