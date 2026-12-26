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
        module = importlib.import_module(self._target)
        if "_adopt" in globals() and "._" not in self._target:
            _adopt(module)  # a module first imported through the alias
        return module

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


def _adopt(module):
    """Classes and functions of a public ngboost_neo module say ``ngboost...``.

    A saved model names its classes by module (pickle by reference; the list of
    trusted types skops asks for). With this package installed they are the
    reference's names, so a file written here loads with the reference and with
    code that trusts ``ngboost.api.NGBRegressor``, and the other way round.
    Without this package the classes stay ``ngboost_neo...``.
    """
    for obj in list(vars(module).values()):
        name = getattr(obj, "__module__", None)
        if not isinstance(name, str) or not (isinstance(obj, type) or callable(obj)):
            continue
        if (name == _SOURCE or name.startswith(_SOURCE + ".")) and "._" not in name:
            try:
                obj.__module__ = _ALIAS + name[len(_SOURCE):]
            except (AttributeError, TypeError):
                pass


for _name, _module in list(sys.modules.items()):
    if (_name == _SOURCE or _name.startswith(_SOURCE + ".")) and "._" not in _name:
        _adopt(_module)
