"""Drop-in alias: ``import ngboost`` gives ngboost_neo.

Installing this package (it is separate from ngboost_neo and cannot be installed
next to the Python reference, which owns the same name) makes existing code and
pickles that refer to ``ngboost`` use ngboost_neo. Every ``ngboost.x`` module is
the ``ngboost_neo.x`` module itself, so classes are identical objects under both
names.
"""

import importlib
import importlib.abc
import importlib.util
import sys

import ngboost_neo as _neo

_SOURCE = "ngboost_neo"
_ALIAS = __name__


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self._target = target

    def create_module(self, spec):
        return importlib.import_module(self._target)

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Resolves ``ngboost.x`` to the already importable ``ngboost_neo.x``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_ALIAS + "."):
            return None
        source = _SOURCE + fullname[len(_ALIAS):]
        if importlib.util.find_spec(source) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(source))


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

for _name, _module in list(sys.modules.items()):
    if _name.startswith(_SOURCE + "."):
        sys.modules.setdefault(_ALIAS + _name[len(_SOURCE):], _module)

from ngboost_neo import *  # noqa: E402,F401,F403  pylint: disable=wrong-import-position
from ngboost_neo import __all__  # noqa: E402,F401  pylint: disable=wrong-import-position

# code that checks the version asks which ngboost behaviour it gets
__version__ = _neo.__reference_version__

for _attr in ("distns", "scores", "learners", "manifold", "helpers", "evaluation", "api", "ngboost"):
    globals()[_attr] = importlib.import_module(_ALIAS + "." + _attr)
