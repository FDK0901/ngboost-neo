"""Which Python distribution classes a native kernel may stand in for.

A kernel replaces the score / d_score / metric methods of a built-in
distribution only while those methods are the ones this package defined. The
originals are recorded when a class is created; `unmodified` compares them later,
so a subclass or a monkeypatched method sends the fit down the Python path.
"""

import inspect

_SCORE_METHODS = ("score", "d_score", "metric", "total_score", "grad", "_natural_gradient")
_ORIGINALS = {}
_FITS = {}


def _score_classes(dist):
    return list(getattr(dist, "scores", None) or []) + list(
        getattr(dist, "censored_scores", None) or []
    )


def register(dist):
    """Record the methods of `dist` (and of its score classes) as originals."""
    if "_ngb_native" not in dist.__dict__ and "_ngb_fast" not in dist.__dict__:
        return dist
    record = {("dist", "__init__"): dist.__init__}
    if "_ngb_sampled" in dist.__dict__:
        record[("dist", "sample")] = dist.sample  # its metric is made of samples
    for score_cls in _score_classes(dist):
        for name in _SCORE_METHODS:
            record[(score_cls, name)] = getattr(score_cls, name, None)
    _ORIGINALS[dist] = record
    _FITS[dist] = inspect.getattr_static(dist, "fit", None)
    return dist


def unmodified(dist):
    """True if `dist` is a registered built-in whose methods are untouched."""
    record = _ORIGINALS.get(dist)
    if record is None:
        return False
    if set(c for c, _ in record if c != "dist") != set(_score_classes(dist)):
        return False
    for (owner, name), original in record.items():
        current = getattr(dist if owner == "dist" else owner, name, None)
        if current is not original:
            return False
    return True


def fit_unmodified(dist):
    """True if `dist` still has the `fit` it was defined with."""
    return dist in _FITS and inspect.getattr_static(dist, "fit", None) is _FITS[dist]


def manifold_is_standard(est):
    """True if est.Manifold is what manifold(Score, dist_class) builds for a
    registered distribution, with nothing overridden on the way."""
    dist = est.Dist
    manifold = getattr(est, "Manifold", None)
    dist_class = getattr(est, "_dist_class", None)
    if manifold is None or dist_class is None:
        return False
    bases = manifold.__bases__
    if len(bases) != 2 or bases[1] is not dist_class:
        return False
    if any(name in manifold.__dict__ for name in _SCORE_METHODS + ("__init__",)):
        return False
    impl = bases[0]
    if not issubclass(impl, est.Score):
        return False
    scores = list(getattr(dist, "scores", None) or [])
    censored = list(getattr(dist, "censored_scores", None) or [])
    if dist_class is dist:
        return impl in scores
    if dist_class.__bases__ != (dist,):
        return False
    extra = set(dist_class.__dict__) - {"__module__", "__doc__", "__qualname__", "__firstlineno__", "__static_attributes__"}
    if dist_class.__dict__.get("_basedist") is dist:
        # utils.SurvivalDistnClass(dist): censored scores, fit on the times
        return impl in censored and extra <= {"_basedist", "scores", "fit"}
    # Distn.uncensor(Score): the censored score with every row an event
    if extra - {"scores"}:
        return False
    return (
        impl.__name__ == "UncensoredScore"
        and len(impl.__bases__) == 2
        and impl.__bases__[0] in censored
        and set(impl.__dict__) - {"__module__", "__doc__", "__qualname__", "__firstlineno__", "__static_attributes__"} <= {"score", "d_score"}
    )
