"""Gradient boosting reserving method: claims development learned across all companies.

Chain ladder estimates each triangle's development from that triangle alone. Here one model per loss
basis (paid, incurred) is trained on every company's observed development steps at the valuation, so
small companies borrow strength from large ones, and the model can use information chain ladder
ignores (company size, loss ratio to date, the other loss basis).

    Target    incremental loss ratio of the next development year: (C[k+1] - C[k]) / premium
    Features  line, development year k, log premium, paid and incurred loss ratio to date, the last
              incremental loss ratio (paid and incurred), and the average incremental loss ratio at
              year k for the company and for the line (other accident years only, so a training row
              never sees its own target)
    Weights   premium (chain ladder is volume weighted too)

Projection is recursive: predict year k+1 for paid and incurred together, add it, repeat up to the
oldest accident year's age (no tail, like the other methods). No leakage: the model only sees the
triangle known at the valuation (load_development keeps calendar_year <= valuation).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from reserving_platform.modelling.methods import _finish

METHOD = "gradient_boosting"
VALUES = {"paid": "cum_paid_loss", "incurred": "reported_incurred"}   # value type -> fact table column
KEYS = ["lob", "grcode", "accident_year"]
FEATURES = ["lob", "lag", "log_premium", "paid_lr", "incurred_lr", "last_step_paid", "last_step_incurred",
            "company_step_paid", "company_step_incurred", "line_step_paid", "line_step_incurred"]
FEATURE_LABELS = {
    "lob": "Line of business", "lag": "Development year", "log_premium": "Company size (premium)",
    "paid_lr": "Paid loss ratio to date", "incurred_lr": "Incurred loss ratio to date",
    "last_step_paid": "Last year's paid development", "last_step_incurred": "Last year's incurred development",
    "company_step_paid": "Company's usual paid development", "company_step_incurred":
    "Company's usual incurred development", "line_step_paid": "Line's usual paid development",
    "line_step_incurred": "Line's usual incurred development"}
DEFAULT_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                      l2_regularization=1.0)


def development_panel(df: pd.DataFrame) -> pd.DataFrame:
    """One row per company, accident year and observed development year (lag).

    df: fact_loss_development rows known at the valuation. Adds premium (latest known for the accident
    year), last_step_<v> (this year's incremental loss ratio) and next_<v> (the next year's cumulative
    value, NaN on the latest diagonal).
    """
    p = (df.rename(columns={"development_lag": "lag", "earned_prem_net": "premium",
                            **{col: v for v, col in VALUES.items()}})
         [[*KEYS, "lag", "premium", *VALUES]].sort_values([*KEYS, "lag"]).reset_index(drop=True))
    p["premium"] = p.groupby(KEYS).premium.transform("last")
    prem = p.premium.where(p.premium > 0)
    g = p.groupby(KEYS)
    for v in VALUES:
        p[f"last_step_{v}"] = (p[v] - g[v].shift(1).fillna(0)) / prem
        p[f"next_{v}"] = g[v].shift(-1)
    return p


def _training_pairs(panel: pd.DataFrame) -> pd.DataFrame:
    pairs = panel.dropna(subset=[f"next_{v}" for v in VALUES])
    return pairs[pairs.premium > 0]


def _step_stats(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summed premium and development per (company, lag) and per (line, lag)."""
    d = pairs.assign(**{f"dc_{v}": pairs[f"next_{v}"] - pairs[v] for v in VALUES})
    cols = ["premium", *(f"dc_{v}" for v in VALUES)]
    return d.groupby(["lob", "grcode", "lag"])[cols].sum(), d.groupby(["lob", "lag"])[cols].sum()


def _features(rows: pd.DataFrame, company: pd.DataFrame, line: pd.DataFrame, lobs: list[str],
              leave_one_out: bool) -> pd.DataFrame:
    """Feature matrix. leave_one_out removes each row's own development step from the averages
    (training rows); projection rows are not in the averages to begin with."""
    prem = rows.premium.where(rows.premium > 0)
    X = pd.DataFrame({
        "lob": pd.Categorical(rows.lob, categories=lobs),
        "lag": rows.lag,
        "log_premium": np.log1p(rows.premium.clip(lower=0)),
        "paid_lr": rows.paid / prem,
        "incurred_lr": rows.incurred / prem,
        "last_step_paid": rows.last_step_paid,
        "last_step_incurred": rows.last_step_incurred,
    }, index=rows.index)
    own_prem = rows.premium.where(rows.premium > 0, 0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, stats, keys in (("company", company, ["lob", "grcode", "lag"]), ("line", line, ["lob", "lag"])):
            s = stats.reindex(pd.MultiIndex.from_frame(rows[keys]))
            for v in VALUES:
                num, den = s[f"dc_{v}"].to_numpy(), s.premium.to_numpy()
                if leave_one_out:
                    num = num - np.where(own_prem > 0, (rows[f"next_{v}"] - rows[v]).to_numpy(), 0)
                    den = den - own_prem
                X[f"{name}_step_{v}"] = np.where(den > 0, num / den, np.nan)
    return X[FEATURES]


class DevelopmentModel:
    """One gradient boosting regressor per loss basis, fitted on one valuation's development panel."""

    def __init__(self, params: dict | None = None, random_state: int = 0):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.random_state = random_state

    def fit(self, panel: pd.DataFrame) -> "DevelopmentModel":
        pairs = _training_pairs(panel)
        self.company, self.line = _step_stats(pairs)
        self.lobs = sorted(panel.lob.unique())
        X = _features(pairs, self.company, self.line, self.lobs, leave_one_out=True)
        # A feature with no values at all (e.g. the leave-one-out averages when only two accident years are
        # known) carries no information, and scikit-learn >= 1.9 cannot bin it: hold it constant instead.
        self.empty_ = [c for c in FEATURES if c != "lob" and X[c].isna().all()]
        self.X_ = self._fill_empty(X)
        self.w_ = pairs.premium.to_numpy()
        self.y_, self.models = {}, {}
        for v in VALUES:
            y = (pairs[f"next_{v}"] - pairs[v]) / pairs.premium
            lo, hi = y.quantile([0.005, 0.995])             # erratic small triangles: cap the extremes
            self.y_[v] = y.clip(lo, hi).to_numpy()
            self.models[v] = HistGradientBoostingRegressor(
                **self.params, early_stopping=False, random_state=self.random_state
            ).fit(self.X_, self.y_[v], sample_weight=self.w_)
        return self

    def _fill_empty(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(**{c: 0.0 for c in self.empty_}) if self.empty_ else X

    def project(self, panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Expected cumulative paid and incurred at every future lag up to `horizon`.

        Returns KEYS, lag, premium, paid, incurred for future cells only.
        """
        state = panel.groupby(KEYS).tail(1).copy()
        out = []
        while not (state := state[state.lag < horizon]).empty:
            X = self._fill_empty(_features(state, self.company, self.line, self.lobs, leave_one_out=False))
            prem = state.premium.where(state.premium > 0, 0)
            state = state.copy()
            for v in VALUES:
                step = self.models[v].predict(X)
                state[v] = state[v] + prem * step
                state[f"last_step_{v}"] = step
            state["lag"] += 1
            out.append(state[[*KEYS, "lag", "premium", *VALUES]])
        cols = [*KEYS, "lag", "premium", *VALUES]
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)

    def importance(self, n_repeats: int = 5, max_rows: int = 5000) -> pd.DataFrame:
        """Permutation importance on the training rows: fall in weighted R^2 when a feature is shuffled."""
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(self.X_), size=min(max_rows, len(self.X_)), replace=False)
        rows = []
        for v, model in self.models.items():
            imp = permutation_importance(model, self.X_.iloc[idx], self.y_[v][idx], sample_weight=self.w_[idx],
                                         n_repeats=n_repeats, random_state=self.random_state)
            rows += [(v, f, FEATURE_LABELS[f], m, s)
                     for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std, strict=True)]
        return pd.DataFrame(rows, columns=["value_type", "feature", "feature_label", "importance", "importance_sd"])


def gradient_boosting(df: pd.DataFrame, valuation_year: int, params: dict | None = None
                      ) -> tuple[pd.DataFrame, pd.DataFrame, DevelopmentModel]:
    """Fit and project at one valuation.

    Returns (results in the methods.py layout with level / value_type, at company and industry level;
    projected cells as long rows level, lob, grcode, value_type, method, accident_year,
    development_lag, value; the fitted model).
    """
    panel = development_panel(df)
    horizon = valuation_year - int(panel.accident_year.min()) + 1
    model = DevelopmentModel(params).fit(panel)
    future = model.project(panel, horizon)

    latest = panel.groupby(KEYS).tail(1).set_index(KEYS)
    final = future[future.lag == horizon].set_index(KEYS)[list(VALUES)]
    ultimate = final.reindex(latest.index).fillna(latest[list(VALUES)])   # oldest year: already at horizon

    results, paths = [], []
    for v in VALUES:
        company = pd.DataFrame({"latest": latest[v], "premium": latest.premium, "ult": ultimate[v]}).reset_index()
        industry = company.groupby(["lob", "accident_year"], as_index=False)[["latest", "premium", "ult"]].sum()
        for level, frame in (("company", company), ("industry", industry)):
            dev = frame.drop(columns="ult")
            with np.errstate(divide="ignore", invalid="ignore"):
                dev["cdf"] = np.where(frame.latest != 0, frame.ult / frame.latest, np.nan)
            res = _finish(dev, frame.ult, METHOD).assign(level=level, value_type=v)
            results.append(res if level == "company" else res.assign(grcode=None))

        cells = future.rename(columns={"lag": "development_lag", v: "value"})
        cells = cells[[*KEYS, "development_lag", "value"]]
        line_cells = cells.groupby(["lob", "accident_year", "development_lag"], as_index=False).value.sum()
        paths += [cells.assign(level="company", value_type=v, method=METHOD),
                  line_cells.assign(level="industry", grcode=None, value_type=v, method=METHOD)]
    return pd.concat(results, ignore_index=True), pd.concat(paths, ignore_index=True), model
