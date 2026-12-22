"""Shared set-up for the experiment scripts: data -> demand model -> scenario factory (one definition, used everywhere)."""
import numpy as np
from . import data, ml, scenarios as sc, optimise as op


class World:
    def __init__(self, cfg, device, xgb_device="cpu"):
        self.cfg, self.dev = cfg, device
        d = self.d = data.load(cfg)
        c = ml._cells(d); sp = ml.split_rows(d)
        fit, val = sp["train"] & c["valid"], sp["cal"] & c["valid"]
        X, _ = ml.make_features(d, c["u"], fit)
        self.model, self.sigma = ml.fit_aft(X, c["u"], c["cens"], fit, cfg, val, xgb_device)
        self.pu = ml.predict_u(self.model, X, cfg)
        self.res = sc.log_residuals(self.pu, c["u"], c["valid"], cfg.ML_SHIFT)
        self.pre, self.test = sc.days_of(d, "train", "cal"), sc.days_of(d, "test")

    def instance(self, S, seed, held_out=False, growth=None, cond_days=None):
        """Optimisation scenarios (conditions from Sep-Dec) or final ones (conditions from the held-out Jan-Feb days).
        `cond_days` overrides the choice of conditions days (e.g. to leave out, or keep only, the Spring Festival week)."""
        cond = cond_days if cond_days is not None else (self.test if held_out else self.pre)
        L, _ = sc.generate(self.d, self.pu, self.res, S, seed, cond, self.pre,
                           growth or self.cfg.GROWTH_CASES, self.cfg.ML_SHIFT)
        return op.Instance(self.cfg, self.d["cap"], self.d["A"], L, self.dev)
