"""Fits every distribution the MLX device scores, over and over, and reports any
whose model is not the same bytes every time. Run several at once, so that the
GPU is shared (see LoadRow in src/backend/mlx/mlx_hist.cc):

    for i in 1 2 3; do python tools/mlx_soak.py 60 & done; wait
"""
import sys, warnings, time; sys.path[:0]=["python","tests/hist"]; warnings.filterwarnings("ignore")
import numpy as np, ngboost_neo, ngboost_neo.distns as D, ngboost_neo.scores as NS
from test_on_device import REGRESSION, CLASSIFICATION, SURVIVAL, _data, _dist, COMMON
C=[]
for d,s,k in REGRESSION: X,y,_=_data(k); C.append((d+s,ngboost_neo.NGBRegressor,dict(Dist=_dist(d),Score=getattr(NS,s)),(X,y)))
for d,k in CLASSIFICATION: X,y,_=_data(k); C.append((d,ngboost_neo.NGBClassifier,dict(Dist=_dist(d)),(X,y)))
X,y,r=_data("real",n=4000)
for p in (1,2,3): C.append((f"mvn{p}",ngboost_neo.NGBRegressor,dict(Dist=D.MultivariateNormal(p)),(X,np.column_stack([y+j*r.randn(len(y)) for j in range(p)]))))
C.append(("k10",ngboost_neo.NGBClassifier,dict(Dist=D.k_categorical(10)),(X,np.digitize(y,np.quantile(y,np.arange(.1,1,.1))))))
C.append(("k4",ngboost_neo.NGBClassifier,dict(Dist=D.k_categorical(4)),(X,np.digitize(y,np.quantile(y,[.25,.5,.75])))))
seen={}; first={}; T=time.time(); reps=0
while time.time()-T<float(sys.argv[1]):
    for n,c,k,a in C:
        t=time.time(); m=c(device="mlx",**dict(COMMON,n_estimators=6),**k).fit(*a); first.setdefault(n,time.time()-t); assert m._state().report["on_device"],n
        seen.setdefault(n,set()).add(m.pred_param(a[0]).tobytes())
    reps+=1
print(reps,"rounds; not reproducible:",{n:len(v) for n,v in seen.items() if len(v)>1},"slowest first fit: %.2f s" % max(first.values()))
sys.exit(any(len(v)>1 for v in seen.values()))
