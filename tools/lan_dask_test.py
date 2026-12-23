"""Distributed fit across machines with different GPUs (see docs/distributed.md).

Start a scheduler and one worker per machine, then run this next to the
scheduler:  python tools/lan_dask_test.py tcp://<scheduler-ip>:8786
"""
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def main(address):
    import dask.array as da
    from distributed import Client
    from sklearn.utils import check_random_state

    import ngboost_neo
    from ngboost_neo.dask import DaskNGBRegressor

    client = Client(address)
    workers = client.scheduler_info()["workers"]
    print("workers:", [(w["host"], w["nthreads"]) for w in workers.values()])
    print("devices:", client.run(lambda: __import__("ngboost_neo")._core.device_info("gpu")))

    rng = np.random.RandomState(0)
    n, p = 400_000, 30
    X = rng.randn(n, p)
    X[rng.rand(n, p) < 0.02] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1]) * 3) + rng.randn(n) * 0.5
    kw = dict(n_estimators=20, verbose=False, random_state=7, learning_rate=0.1, col_sample=0.8)

    chunks = n // (2 * len(workers))
    dX, dy = da.from_array(X, chunks=(chunks, -1)), da.from_array(y, chunks=chunks)
    model = DaskNGBRegressor(device="gpu", **kw)
    model.client = client
    t = time.perf_counter()
    model.fit(dX, dy)
    print(f"distributed fit on {model.n_workers_} workers: {time.perf_counter() - t:.2f} s")

    seed = int(check_random_state(7).randint(np.iinfo(np.int32).max))
    t = time.perf_counter()
    single = ngboost_neo.NGBRegressor(**dict(kw, random_state=seed, tree_method="hist", device="cpu")).fit(X, y)
    print(f"single-process CPU hist fit here: {time.perf_counter() - t:.2f} s")
    same_values = all(
        a.tree_.value.tobytes() == b.tree_.value.tobytes()
        for ra, rb in zip(model.base_models, single.base_models) for a, b in zip(ra, rb)
    )
    print("leaf values identical to the single-process CPU model:", same_values)
    print("step sizes identical:", model.scalings == single.scalings)
    print("predictions identical:", np.array_equal(model.pred_param(X[:5000]), single.pred_param(X[:5000])))
    ok = same_values and model.scalings == single.scalings and model.n_workers_ == len(workers)
    print("LAN DISTRIBUTED TEST", "PASSED" if ok else "FAILED")
    client.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
