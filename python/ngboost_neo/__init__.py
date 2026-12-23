"""ngboost-neo: NGBoost with a native C++ core and selectable backends.

The public classes and functions are those of the Python reference
implementation of NGBoost (https://github.com/stanfordmlgroup/ngboost).
"""

from .api import NGBClassifier, NGBRegressor, NGBSurvival
from .helpers import load_ngboost_model
from .ngboost import NGBoost

__all__ = [
    "NGBClassifier",
    "NGBRegressor",
    "NGBSurvival",
    "NGBoost",
    "load_ngboost_model",
]

__version__ = "0.1.0"

# Use the same linear algebra NumPy uses (see _native.bind_numpy_lapack).
from . import _native as _native  # noqa: E402  pylint: disable=wrong-import-position

_native.bind_numpy_lapack()
