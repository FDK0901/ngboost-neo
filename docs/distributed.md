# Distributed training

Layout: one worker process per device (one per GPU, or several CPU workers),
each holding a share of the rows. Every worker runs the same boosting loop on
its rows, and the workers combine what has to be global among themselves with
XGBoost's collective layer (`third_party/xgboost_collective`): integer sums by
ring allreduce, rank 0's decisions down a binomial tree. A tracker (`Hub`)
introduces the workers to each other and carries no training data.

| Quantity | How it is made global |
|---|---|
| Bin boundaries | each worker sends a sample of every feature; rank 0 merges them, places the cuts and broadcasts them (once per fit) |
| Tree statistics and histograms | integer (fixed-point) sums over all workers, per tree level |
| Split decisions, step size | computed from the global sums; rank 0's values are broadcast so that workers on different hardware cannot diverge |
| Losses, norms, validation loss, the non-finite-gradient check | sums (or a maximum) over all workers |
| Starting parameters | fitted once on the client from all targets |
| Column subsample | drawn from a generator seeded alike on all workers |
| Row subsample | drawn by each worker from its own rows |

Because the histograms are integers, their sum does not depend on how the rows
are split between workers. With `minibatch_frac=1.0` and up to 2**20 rows (the
size up to which the bin boundaries use every row) the distributed model has
the same splits, leaf values, step sizes and predictions as a single process
with `tree_method="hist"`: exactly when the workers score on their CPUs, and
with parameters equal to rounding when they score on their GPUs. This is tested
for 1, 2 and 5 workers, for a Dask cluster of worker processes, and across two
machines with different GPUs.

## Dask

```python
from dask.distributed import Client
from ngboost_neo.dask import DaskNGBRegressor, DaskNGBClassifier, DaskNGBSurvival

client = Client("tcp://scheduler:8786")
model = DaskNGBRegressor(device="gpu", n_estimators=500)
model.client = client          # optional; defaults to the current client
model.fit(dX, dy, sample_weight=dw, X_val=dXv, Y_val=dyv)
model.predict(dX)              # dask in, dask out; NumPy in, NumPy out

DaskNGBSurvival().fit(dX, dT, dE, X_val=dXv, T_val=dTv, E_val=dEv)
```

The tracker runs in the scheduler process and listens on a free TCP port.
Workers must be able to reach the scheduler host on it, and each other on the
port each of them opens. `device="gpu"` selects the GPU
backend each worker's build has, so one setting serves a cluster with NVIDIA
and AMD machines.

A cluster across two machines:

```sh
# on the scheduler machine
dask scheduler --host <ip> --port 8786
dask worker tcp://<ip>:8786 --nworkers 1 --nthreads 4
# on every other machine (ngboost_neo importable, GPU runtime on the library path)
dask worker tcp://<ip>:8786 --nworkers 1 --nthreads 4
# then, next to the scheduler
python tools/lan_dask_test.py tcp://<ip>:8786
```

GPU workers keep their share of the fit on the device: the
parameters, scores and gradients of their rows, their histograms and their part
of the line search; only sums travel between workers. The two ways of running an
iteration exchange different messages, so the workers agree at the start: the
device loop is used only if every worker can run it. A group with a CPU-only
worker, or a distribution without a device kernel, scores on the CPUs
(and still builds histograms on whatever devices there are). After a fit,
`model.fit_report_` holds the first worker's account: `device`, `on_device`,
timings.

Several workers may share one GPU, but not without risk on a GPU that also
drives a display: on the test laptop (Radeon RX 5500M, ROCm 6.4), three to four
processes computing at once twice kept the display server's own job waiting
until the driver reset the GPU, which ended every process using it. One process
per such GPU has not done that.

## What is not supported

- Python callbacks (custom distributions or scores, other base learners, loss
  monitors) and `tree_method="exact"`: a clear error is raised.
- Recovery: a failed or killed worker ends the fit on every worker with an
  exception; their processes live on.
- Windows.
