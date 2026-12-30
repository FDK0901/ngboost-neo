"""ngboost-neo: NGBoost with a native C++ core and selectable backends.

The public classes and functions are those of the Python reference
implementation of NGBoost (https://github.com/stanfordmlgroup/ngboost).
"""

from .api import NGBClassifier, NGBRegressor, NGBSurvival
from .ngboost import NGBoost

__all__ = [
    "NGBClassifier",
    "NGBRegressor",
    "NGBSurvival",
    "NGBoost",
]

__version__ = "0.1.0"
# The release of the Python reference whose behaviour this package has; what
# `ngboost.__version__` says through the ngboost-neo-compat alias. (The reference
# followed is commit ad1293c of its master branch: release 0.7.1 and six commits
# that are not released yet, whose version still says 0.7.1.)
__reference_version__ = "0.7.1"

# Use the linear algebra and the exp / log / power NumPy itself uses on this
# machine (see _native.bind_numpy_lapack and _native.bind_numpy_math).
from . import _native as _native  # noqa: E402  pylint: disable=wrong-import-position

_native.ensure_numpy_backends()
