"""NGBoost distributions"""

from .beta import Beta
from .beta_bernoulli import BetaBernoulli
from .betabinomial import BetaBinomial, BetaBinomialEstN
from .categorical import Bernoulli, k_categorical
from .cauchy import Cauchy
from .distn import ClassificationDistn, Distn, RegressionDistn
from .exponential import Exponential
from .gamma import Gamma
from .halfnormal import HalfNormal
from .laplace import Laplace
from .logitnormal import LogitNormal
from .lognormal import LogNormal
from .multivariate_normal import MultivariateNormal
from .negative_binomial import NegativeBinomial
from .normal import Normal, NormalFixedMean, NormalFixedVar
from .poisson import Poisson
from .t import T, TFixedDf, TFixedDfFixedVar
from .weibull import Weibull

__all__ = [
    "Beta",
    "BetaBernoulli",
    "BetaBinomial",
    "BetaBinomialEstN",
    "Bernoulli",
    "k_categorical",
    "Cauchy",
    "ClassificationDistn",
    "Distn",
    "RegressionDistn",
    "Exponential",
    "Gamma",
    "HalfNormal",
    "Laplace",
    "LogNormal",
    "LogitNormal",
    "MultivariateNormal",
    "NegativeBinomial",
    "Normal",
    "NormalFixedMean",
    "NormalFixedVar",
    "Poisson",
    "T",
    "TFixedDf",
    "TFixedDfFixedVar",
    "Weibull",
]

# Record the built-in classes a native kernel can stand in for (see _registry).
from ngboost_neo import _registry as _registry  # noqa: E402  pylint: disable=wrong-import-position
from .cauchy import CauchyFixedVar as _CauchyFixedVar  # noqa: E402  pylint: disable=wrong-import-position

for _cls in [globals()[_name] for _name in __all__] + [_CauchyFixedVar]:
    if isinstance(_cls, type):
        _registry.register(_cls)
del _cls
