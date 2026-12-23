"""The NGBoost Cauchy distribution and scores"""

from ngboost_neo.distns.t import (
    TFixedDf,
    TFixedDfFixedVar,
    TFixedDfFixedVarLogScore,
    TFixedDfLogScore,
)

CauchyLogScore = TFixedDfLogScore


class Cauchy(TFixedDf):
    _ngb_native = ("TFixedDf", 0, "fixed_df")
    fixed_df = 1.0

    # scipy.stats.cauchy takes loc and scale only, so params has no df
    @property
    def params(self):
        return {"loc": self.loc, "scale": self.scale}


CauchyFixedVarLogScore = TFixedDfFixedVarLogScore


class CauchyFixedVar(TFixedDfFixedVar):
    _ngb_native = ("TFixedDfFixedVar", 0, "fixed_df")
    fixed_df = 1.0

    # scipy.stats.cauchy takes loc and scale only, so params has no df
    @property
    def params(self):
        return {"loc": self.loc, "scale": self.scale}
