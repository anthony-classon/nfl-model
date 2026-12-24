"""Ridge regressions for margin and total, turned into probabilities.

Linear on purpose: each prediction is exactly an average game plus one contribution per input,
so the reasons shown on the page are the model, not an approximation of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from .features import MARGIN_COLS, TOTAL_COLS

FIRST_TRAIN = 2001       # 1999-2000 only warm up the ratings
HALF_LIFE = 12.0         # seasons; older games count for less


@dataclass
class Ridge:
    """Weighted ridge regression on standardised inputs.

    With `symmetric=True` there is no intercept: two equal teams on a neutral field are predicted
    to tie, and `home` (the running league-wide home edge) is left unpenalised.
    """
    cols: list
    alpha: float
    symmetric: bool = False

    def fit(self, df, y, w):
        X = df[self.cols].to_numpy(float)
        w = w / w.mean()
        mean = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=w))
        self.mean = np.zeros_like(mean) if self.symmetric else mean
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.base = 0.0 if self.symmetric else float(np.average(y, weights=w))
        Z = (X - self.mean) / self.sd
        pen = np.array([0.0 if self.symmetric and c == "home" else self.alpha for c in self.cols])
        A = (Z * w[:, None]).T @ Z + np.diag(pen)
        self.coef = np.linalg.solve(A, (Z * w[:, None]).T @ (y - self.base))
        return self

    def predict(self, df):
        return self.base + self.contributions(df).sum(axis=1).to_numpy()

    def contributions(self, df):
        """Points added by each input. base + the row sum is exactly the prediction."""
        Z = (df[self.cols].to_numpy(float) - self.mean) / self.sd
        return pd.DataFrame(Z * self.coef, columns=self.cols, index=df.index)


GRID = np.arange(-80, 81)


def key_number_weights(margins, preds, sd):
    """Football margins pile up on 3, 7, 10...; learn how much from training games."""
    seen = np.bincount(np.abs(margins.astype(int)).clip(0, 80), minlength=81).astype(float)
    exp = np.zeros(81)
    dens = norm.pdf(GRID[None, :], preds[:, None], sd)
    np.add.at(exp, np.abs(GRID), dens.sum(axis=0))
    return (seen + 20) / (exp + 20)


@dataclass
class GameModel:
    alpha_margin: float = 300.0
    alpha_total: float = 700.0
    margin_cols: list = field(default_factory=lambda: list(MARGIN_COLS))
    total_cols: list = field(default_factory=lambda: list(TOTAL_COLS))

    def fit(self, df: pd.DataFrame):
        d = df[df.margin.notna() & (df.season >= FIRST_TRAIN)]
        w = (0.5 ** ((d.season.max() - d.season) / HALF_LIFE)).to_numpy(float)
        self.m = Ridge(self.margin_cols, self.alpha_margin, symmetric=True).fit(d, d.margin.to_numpy(float), w)
        self.t = Ridge(self.total_cols, self.alpha_total).fit(d, d.total.to_numpy(float), w)
        pm, pt = self.m.predict(d), self.t.predict(d)
        dof = 1 + len(self.margin_cols) / len(d)
        self.sd_m = float(np.sqrt(np.average((d.margin - pm) ** 2, weights=w)) * dof)
        self.sd_t = float(np.sqrt(np.average((d.total - pt) ** 2, weights=w)) * dof)
        self.key = key_number_weights(d.margin.to_numpy(), pm, self.sd_m)
        return self

    def margin_dist(self, mu):
        d = norm.pdf(GRID[None, :], np.atleast_1d(mu)[:, None], self.sd_m) * self.key[np.abs(GRID)]
        return d / d.sum(axis=1, keepdims=True)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        mu, tot = self.m.predict(df), self.t.predict(df)
        d = self.margin_dist(mu)
        tie = d[:, GRID == 0][:, 0]
        win = d[:, GRID > 0].sum(axis=1)
        return pd.DataFrame({"pred_margin": mu, "pred_total": tot, "p_home": win / (1 - tie)}, index=df.index)

    def cover_probs(self, mu, spread):
        """P(home covers), P(push). `spread` > 0 means the home side is favoured by that many."""
        d = self.margin_dist(mu)
        line = np.atleast_1d(spread)[:, None]
        return (d * (GRID[None, :] > line)).sum(1), (d * (GRID[None, :] == line)).sum(1)

    def over_probs(self, tot, line):
        tot, line = np.atleast_1d(tot).astype(float), np.atleast_1d(line).astype(float)
        whole = np.isclose(line % 1, 0)
        push = np.where(whole, norm.cdf(line + .5, tot, self.sd_t) - norm.cdf(line - .5, tot, self.sd_t), 0)
        over = 1 - norm.cdf(np.where(whole, line + .5, line), tot, self.sd_t)
        return over, push
