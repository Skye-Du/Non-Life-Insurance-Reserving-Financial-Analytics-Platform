"""DeepTriangle: a recurrent neural network for loss reserving (Kuo, 2019, Risks 7(3) 97).

Kuo built DeepTriangle on the CAS Schedule P data used here (the earlier, 1988-1997 release). For each
accident year the network reads the development so far and predicts the rest of it:

    inputs   per development year: incremental paid / premium and case reserve / premium
    encoder  GRU over the observed years (variable length)
    decoder  GRU, one step per future development year, fed the encoding plus learned embeddings of
             the company and the line of business
    outputs  two heads ("multi-task"): incremental paid and case reserves per future year, ReLU outputs
    loss     mean squared error over observed target cells only (masked), both heads equally weighted

Incurred = cumulative paid + case reserves, so one network gives both loss bases.

Training samples at valuation V: every accident year cut at every observed age c, with the observed
years after c as targets. Only cells with calendar_year <= V exist in the input, so nothing after the
valuation is used. Early stopping on a hold-out of companies; the result is the average of several
networks trained from different random starts (Kuo averaged 100; the default here is 5).

Differences from the paper: one network for all six lines (a line embedding is added) rather than one
per line, smaller layers, and squared error weighted by sqrt(premium) so tiny companies' noisy loss
ratios do not dominate. PyTorch is an optional dependency: pip install -e ".[deep]".

python -m reserving_platform.modelling.deep_triangle   (make deep; minutes, not seconds)
"""
import time
import warnings

import numpy as np
import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.modelling.methods import _finish

METHOD = "deep_triangle"
KEYS = ["lob", "grcode", "accident_year"]
DEFAULTS = dict(hidden=32, company_dim=8, lob_dim=3, head=32, epochs=200, patience=15, batch_size=512,
                learning_rate=1e-3, weight_decay=1e-5, holdout_share=0.15, n_models=5, clip=5.0)


def _torch():
    """Import torch quietly (torch 2.2 built for NumPy 1 warns under NumPy 2; _tensor handles it)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch
    return torch


def torch_available() -> bool:
    try:
        _torch()
    except ImportError:
        return False
    return True


def _cfg() -> dict:
    return {**DEFAULTS, **get_settings()["modelling"].get("deep_triangle", {})}


# --------------------------------------------------------------------------- data

def development_arrays(df: pd.DataFrame, valuation_year: int) -> dict:
    """Per (company, accident year): incremental paid and case reserve loss ratios by lag (NaN = unknown).

    df: fact_loss_development rows known at the valuation (calendar_year <= valuation_year).
    """
    horizon = valuation_year - int(df.accident_year.min()) + 1
    d = df.sort_values([*KEYS, "development_lag"])
    prem = d.groupby(KEYS).earned_prem_net.transform("last")
    d = d.assign(premium=prem,
                 incr=d.groupby(KEYS).cum_paid_loss.diff().fillna(d.cum_paid_loss),
                 case=d.reported_incurred - d.cum_paid_loss)
    rows = d[KEYS].drop_duplicates().reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(rows)
    paid = np.full((len(rows), horizon), np.nan)
    case = np.full((len(rows), horizon), np.nan)
    r = idx.get_indexer(pd.MultiIndex.from_frame(d[KEYS]))
    c = d.development_lag.to_numpy() - 1
    ok = (c < horizon) & (d.premium.to_numpy() > 0)
    paid[r[ok], c[ok]] = (d.incr / d.premium).to_numpy()[ok]
    case[r[ok], c[ok]] = (d.case / d.premium).to_numpy()[ok]
    latest = d.groupby(KEYS).tail(1).set_index(KEYS).reindex(idx)
    return {"rows": rows, "paid": paid, "case": case, "horizon": horizon,
            "age": (valuation_year - rows.accident_year + 1).clip(upper=horizon).to_numpy(),
            "premium": latest.premium.to_numpy(), "cum_paid": latest.cum_paid_loss.to_numpy(),
            "incurred": latest.reported_incurred.to_numpy()}


def training_samples(arr: dict, clip: float) -> dict:
    """Every accident year cut at every observed age c (1 <= c < age): input = years 1..c,
    target = years c+1..age (masked beyond). Values are clipped to +-clip (premium multiples)."""
    H = arr["horizon"]
    n_out = H - 1
    X, Y, M, L, R = [], [], [], [], []
    seq = np.stack([arr["paid"], arr["case"]], axis=-1).clip(-clip, clip)     # (n, H, 2)
    for i, age in enumerate(arr["age"]):
        if arr["premium"][i] <= 0 or np.isnan(seq[i, :age]).any():
            continue
        for c in range(1, age):
            x = np.zeros((H, 2), np.float32)
            x[:c] = seq[i, :c]
            y = np.zeros((n_out, 2), np.float32)
            m = np.zeros(n_out, np.float32)
            k = age - c                                   # observed future years
            y[:k] = seq[i, c:age]
            m[:k] = 1
            X.append(x), Y.append(y), M.append(m), L.append(c), R.append(i)
    return {"x": np.array(X), "y": np.array(Y), "mask": np.array(M), "length": np.array(L), "row": np.array(R)}


# --------------------------------------------------------------------------- network

def _build(n_companies: int, n_lobs: int, horizon: int, cfg: dict):
    torch = _torch()
    from torch import nn

    class DeepTriangle(nn.Module):
        def __init__(self):
            super().__init__()
            self.company = nn.Embedding(n_companies, cfg["company_dim"])
            self.lob = nn.Embedding(n_lobs, cfg["lob_dim"])
            self.encoder = nn.GRU(2, cfg["hidden"], batch_first=True)
            dec_in = cfg["hidden"] + cfg["company_dim"] + cfg["lob_dim"]
            self.decoder = nn.GRU(dec_in, cfg["hidden"], batch_first=True)
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(cfg["hidden"], cfg["head"]), nn.ReLU(),
                                                      nn.Linear(cfg["head"], 1), nn.ReLU()) for _ in range(2)])
            self.steps = horizon - 1

        def forward(self, x, length, company, lob):
            packed = nn.utils.rnn.pack_padded_sequence(x, length.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.encoder(packed)                                  # (1, B, hidden): state after year c
            ctx = torch.cat([h[-1], self.company(company), self.lob(lob)], dim=-1)
            out, _ = self.decoder(ctx.unsqueeze(1).repeat(1, self.steps, 1))
            return torch.cat([head(out) for head in self.heads], dim=-1)  # (B, steps, 2): paid, case

    return DeepTriangle()


def _tensor(a, dtype="float32"):
    """numpy -> torch. Falls back to lists where torch was built against an older NumPy major version."""
    torch = _torch()
    a = np.ascontiguousarray(a, dtype=dtype)
    try:
        return torch.from_numpy(a)
    except (RuntimeError, TypeError):
        return torch.tensor(a.tolist(), dtype=getattr(torch, dtype))


def _numpy(t) -> np.ndarray:
    try:
        return t.detach().cpu().numpy()
    except RuntimeError:
        return np.array(t.detach().cpu().tolist(), dtype=np.float32)


def fit_network(samples: dict, company: np.ndarray, lob: np.ndarray, n_companies: int, n_lobs: int,
                horizon: int, weight: np.ndarray, cfg: dict, seed: int) -> tuple[object, list[dict]]:
    """Train one network with early stopping on a hold-out of companies. Returns (model, history)."""
    torch = _torch()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    comp_of_sample = company[samples["row"]]
    held = rng.random(n_companies) < cfg["holdout_share"]
    val = held[comp_of_sample]
    t = {k: _tensor(samples[k]) for k in ("x", "y", "mask")}
    t["length"] = _tensor(samples["length"], "int64")
    t["company"] = _tensor(comp_of_sample, "int64")
    t["lob"] = _tensor(lob[samples["row"]], "int64")
    t["w"] = _tensor(weight[samples["row"]])
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)

    model = _build(n_companies, n_lobs, horizon, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    def loss_on(idx):
        i = _tensor(idx, "int64")
        pred = model(t["x"][i], t["length"][i], t["company"][i], t["lob"][i])
        err = ((pred - t["y"][i]) ** 2).sum(-1) * t["mask"][i] * t["w"][i].unsqueeze(1)
        return err.sum() / (t["mask"][i] * t["w"][i].unsqueeze(1)).sum().clamp(min=1e-9)

    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // cfg["batch_size"])):
            opt.zero_grad()
            loss = loss_on(b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_on(va_idx)) if len(va_idx) else float(loss_on(tr_idx[:2000]))
        history.append({"epoch": epoch + 1, "val_loss": v})
        if v < best - 1e-7:
            best, wait = v, 0
            best_state = {k: p.detach().clone() for k, p in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def deep_triangle(df: pd.DataFrame, valuation_year: int, cfg: dict | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train the ensemble at one valuation and project every open accident year.

    Returns (results in the methods.py layout with level / value_type for company and industry,
    projected cells as long rows, training history per network).
    """
    torch = _torch()

    cfg = {**DEFAULTS, **(cfg or {})}
    arr = development_arrays(df, valuation_year)
    rows, H = arr["rows"], arr["horizon"]
    companies = rows[["lob", "grcode"]].drop_duplicates().reset_index(drop=True)
    company = pd.MultiIndex.from_frame(companies).get_indexer(pd.MultiIndex.from_frame(rows[["lob", "grcode"]]))
    lobs = sorted(rows.lob.unique())
    lob = rows.lob.map({x: i for i, x in enumerate(lobs)}).to_numpy()
    prem = np.nan_to_num(arr["premium"], nan=0.0)
    weight = np.sqrt(np.clip(prem, 0, None)) / max(np.sqrt(np.clip(prem, 0, None)).mean(), 1e-9)
    samples = training_samples(arr, cfg["clip"])

    # Prediction input: each open accident year cut at its current age
    open_ = np.flatnonzero((arr["age"] < H) & (prem > 0))
    seq = np.stack([arr["paid"], arr["case"]], axis=-1).clip(-cfg["clip"], cfg["clip"])
    x = np.zeros((len(open_), H, 2), np.float32)
    for j, i in enumerate(open_):
        x[j, :arr["age"][i]] = np.nan_to_num(seq[i, :arr["age"][i]])

    preds, history = [], []
    for s in range(cfg["n_models"]):
        model, hist = fit_network(samples, company, lob, len(companies), len(lobs), H, weight, cfg, seed=s)
        history += [{**h, "model": s} for h in hist]
        with torch.no_grad():
            p = model(_tensor(x), _tensor(arr["age"][open_], "int64"), _tensor(company[open_], "int64"),
                      _tensor(lob[open_], "int64"))
        preds.append(_numpy(p))
    pred = np.mean(preds, axis=0)                                    # (n_open, H-1, 2) loss ratios

    # Cumulative projections: step s of the decoder is development year age + 1 + s
    cells = []
    for j, i in enumerate(open_):
        a = int(arr["age"][i])
        paid = arr["cum_paid"][i] + np.cumsum(pred[j, : H - a, 0]) * prem[i]
        incurred = paid + pred[j, : H - a, 1] * prem[i]
        for k in range(H - a):
            cells.append((i, a + k + 1, paid[k], incurred[k]))
    cells = pd.DataFrame(cells, columns=["i", "development_lag", "paid", "incurred"])
    cells = pd.concat([rows.iloc[cells.i].reset_index(drop=True), cells.drop(columns="i")], axis=1)

    final = cells[cells.development_lag == H].set_index(KEYS)
    latest = pd.DataFrame({"paid": arr["cum_paid"], "incurred": arr["incurred"], "premium": prem},
                          index=pd.MultiIndex.from_frame(rows))
    results, paths = [], []
    for v in ("paid", "incurred"):
        ult = final[v].reindex(latest.index).fillna(latest[v])
        company_rows = pd.DataFrame({"latest": latest[v], "premium": latest.premium, "ult": ult}).reset_index()
        industry = company_rows.groupby(["lob", "accident_year"], as_index=False)[["latest", "premium", "ult"]].sum()
        for level, frame in (("company", company_rows), ("industry", industry)):
            dev = frame.drop(columns="ult")
            with np.errstate(divide="ignore", invalid="ignore"):
                dev["cdf"] = np.where(frame.latest != 0, frame.ult / frame.latest, np.nan)
            res = _finish(dev, frame.ult, METHOD).assign(level=level, value_type=v)
            results.append(res if level == "company" else res.assign(grcode=None))
        c = cells[[*KEYS, "development_lag", v]].rename(columns={v: "value"})
        paths += [c.assign(level="company", value_type=v, method=METHOD),
                  c.groupby(["lob", "accident_year", "development_lag"], as_index=False).value.sum()
                  .assign(level="industry", grcode=None, value_type=v, method=METHOD)]
    return (pd.concat(results, ignore_index=True), pd.concat(paths, ignore_index=True),
            pd.DataFrame(history))


# --------------------------------------------------------------------------- pipeline step

def merge_into_results() -> None:
    """Copy model_deep_results into model_reserve_results (replacing earlier DeepTriangle rows) and
    refresh the backtest views. Called by this module and by run_models, so neither run drops the other."""
    from reserving_platform.database.connection import get_connection, run_sql_dir

    with get_connection() as con:
        tables = set(con.execute("SELECT table_name FROM information_schema.tables").df().table_name)
        if "model_deep_results" not in tables or "model_reserve_results" not in tables:
            return
        con.execute(f"DELETE FROM model_reserve_results WHERE method = '{METHOD}'")
        con.execute("INSERT INTO model_reserve_results BY NAME SELECT * FROM model_deep_results")
    run_sql_dir("models")


def run() -> pd.DataFrame:
    from reserving_platform.database.connection import get_connection
    from reserving_platform.modelling.methods import OUTPUT_COLUMNS
    from reserving_platform.modelling.triangles import load_development

    if not torch_available():
        raise SystemExit('PyTorch is not installed: pip install -e ".[deep]"')
    settings = get_settings()
    cfg = _cfg()
    years = sorted(set(settings["modelling"]["valuation_years"]) | {settings["etl"]["valuation_year"]})
    current = settings["etl"]["valuation_year"]
    results, histories, projections = [], [], None
    start = time.time()
    print(f"DeepTriangle: {cfg['n_models']} networks per valuation, valuations {years[0]}-{years[-1]}")
    for v in years:
        t0 = time.time()
        res, paths, hist = deep_triangle(load_development(v), v, cfg)
        results.append(res.assign(valuation_year=v))
        histories.append(hist.assign(valuation_year=v))
        if v == current:
            projections = paths.assign(valuation_year=v)
        epochs = hist.groupby("model").epoch.max()
        print(f"  {v}: {epochs.mean():.0f} epochs per network on average, {time.time() - t0:.0f}s")

    keys = ["valuation_year", "level", "lob", "grcode", "value_type"]
    results = pd.concat(results, ignore_index=True)[keys + ["accident_year"] + OUTPUT_COLUMNS]
    projections = projections[["valuation_year", "level", "lob", "grcode", "value_type", "method",
                               "accident_year", "development_lag", "value"]]
    with get_connection() as con:
        for name, df in (("model_deep_results", results), ("model_deep_history", pd.concat(histories)),
                         ("model_deep_projections", projections)):
            con.register("tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
    merge_into_results()
    print(f"DeepTriangle done in {time.time() - start:.0f}s")
    return results


if __name__ == "__main__":
    run()
