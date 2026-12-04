"""Synthetic Schedule P-style data, so the full pipeline can be tested without the CAS files (e.g. in CI)."""
from pathlib import Path

import numpy as np
import pandas as pd

PAID_PATTERN = np.array([0.30, 0.55, 0.72, 0.83, 0.90, 0.94, 0.97, 0.985, 0.995, 1.0])


def make_schedule_p(lob: str, n_companies: int = 6, seed: int = 0, incomplete: bool = True) -> pd.DataFrame:
    """Full 10x10 square (accident years 1998-2007, lags 1-10) for n companies.

    The last company is missing accident year 1998 when `incomplete` is set, to exercise the
    data-quality flags and the eligibility rule.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_companies):
        grcode = 1000 + c
        size = rng.uniform(5_000, 50_000)
        for ay in range(1998, 2008):
            if incomplete and c == n_companies - 1 and ay == 1998:
                continue
            net = round(size * (1 + 0.04 * (ay - 1998)) * rng.uniform(0.9, 1.1))
            ceded = round(net * rng.uniform(0.05, 0.25))
            ultimate = net * 0.7 * rng.lognormal(0, 0.1)
            paid = np.maximum.accumulate(ultimate * PAID_PATTERN * rng.uniform(0.97, 1.03, 10))
            reported = np.maximum(paid, ultimate * np.minimum(1.0, PAID_PATTERN + 0.2))
            bulk = ultimate * (1 - PAID_PATTERN) * 0.4
            for lag in range(1, 11):
                rows.append(dict(
                    GRCODE=grcode, GRNAME=f"Synthetic {lob} Co {c}", AccidentYear=ay,
                    DevelopmentYear=ay + lag - 1, DevelopmentLag=lag,
                    IncurredLosses=round(reported[lag - 1] + bulk[lag - 1]), CumPaidLoss=round(paid[lag - 1]),
                    BulkLoss=round(bulk[lag - 1]), EarnedPremDIR=net + ceded, EarnedPremCeded=ceded,
                    EarnedPremNet=net, Single=c % 2, PostedReserves2007=round(size * 3)))
    return pd.DataFrame(rows)


def write_raw_files(raw_dir: Path, lobs=("wkcomp", "ppauto")) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, lob in enumerate(lobs):
        f = raw_dir / f"{lob}_pos_98-07.csv"
        make_schedule_p(lob, seed=i).to_csv(f, index=False)
        files.append(f)
    return files
