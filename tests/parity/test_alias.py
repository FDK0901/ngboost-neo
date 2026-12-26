"""The optional package that makes ``import ngboost`` give ngboost_neo
(python/ngboost_compat): with it, saved models name the reference's classes, and
files go between the two in both directions. Each side runs in its own process,
since one process cannot hold both packages under the name ``ngboost``."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
ALIAS = os.pathsep.join([str(ROOT / "python" / "ngboost_compat"), str(ROOT / "python")])

WRITE = """
import pickle, sys, numpy as np, ngboost
import skops.io as sio
rng = np.random.RandomState(0); X = rng.randn(120, 3); y = X[:, 0] + rng.randn(120)
models = {"regressor": ngboost.NGBRegressor(n_estimators=6, verbose=False, random_state=0).fit(X, y),
          "classifier": ngboost.NGBClassifier(n_estimators=6, verbose=False, random_state=0).fit(X, (y > 0).astype(int)),
          "survival": ngboost.NGBSurvival(n_estimators=6, verbose=False, random_state=0).fit(X, np.exp(y), np.ones(120))}
for name, m in models.items():
    pickle.dump(m, open(f"{sys.argv[1]}_{name}.pkl", "wb")); sio.dump(m, f"{sys.argv[1]}_{name}.skops")
    np.save(f"{sys.argv[1]}_{name}.npy", m.pred_param(X))
print(ngboost.NGBRegressor.__module__, "ngboost_neo" in sys.modules)
"""

READ = """
import pickle, sys, numpy as np, ngboost
import skops.io as sio
X = np.random.RandomState(0).randn(120, 3)
TRUSTED = ["ngboost.api.NGBClassifier", "ngboost.api.NGBRegressor", "ngboost.api.NGBSurvival",
           "ngboost.distns.lognormal.LogNormal", "ngboost.distns.normal.Normal", "ngboost.scores.LogScore", "sklearn.tree._tree.Tree"]
for name in ("regressor", "classifier", "survival"):
    want = np.load(f"{sys.argv[1]}_{name}.npy")
    assert (pickle.load(open(f"{sys.argv[1]}_{name}.pkl", "rb")).pred_param(X) == want).all(), name
    assert (sio.load(f"{sys.argv[1]}_{name}.skops", trusted=TRUSTED).pred_param(X) == want).all(), name
print("read", "ngboost_neo" in sys.modules)
"""


def run(code, tag, alias):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if alias:
        env["PYTHONPATH"] = ALIAS
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code, tag], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.split()


def test_saved_models_go_both_ways(tmp_path):
    pytest.importorskip("skops.io")
    # the port, as ``ngboost``: its classes say ngboost.api, as the reference's do
    assert run(WRITE, str(tmp_path / "port"), alias=True) == ["ngboost.api", "True"]
    assert run(WRITE, str(tmp_path / "reference"), alias=False) == ["ngboost.api", "False"]
    # the reference reads the port's files, the port the reference's: the same predictions
    assert run(READ, str(tmp_path / "port"), alias=False) == ["read", "False"]
    assert run(READ, str(tmp_path / "reference"), alias=True) == ["read", "True"]


def test_without_the_alias_the_classes_keep_their_own_name():
    import ngboost_neo

    assert ngboost_neo.NGBRegressor.__module__ == "ngboost_neo.api"
