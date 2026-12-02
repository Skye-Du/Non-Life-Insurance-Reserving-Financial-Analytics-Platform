"""Read the raw CAS Schedule P CSV files (one file per line of business)."""
import re

import pandas as pd

from reserving_platform.config import get_settings, path

# e.g. "comauto_pos_98-07.csv", "ppauto_pos98-07 (1).csv" -> "comauto", "ppauto"
_LOB_RE = re.compile(r"^([a-z]+)_pos")

EXPECTED_COLUMNS = [
    "GRCODE", "GRNAME", "AccidentYear", "DevelopmentYear", "DevelopmentLag",
    "IncurredLosses", "CumPaidLoss", "BulkLoss", "EarnedPremDIR", "EarnedPremCeded",
    "EarnedPremNet", "Single", "PostedReserves2007",
]


def lob_from_filename(name: str) -> str:
    m = _LOB_RE.match(name.lower())
    if not m:
        raise ValueError(f"Cannot infer line of business from file name: {name}")
    return m.group(1)


def extract() -> pd.DataFrame:
    """Read every Schedule P file and stack them with a `lob` column."""
    cfg = get_settings()["etl"]
    known = cfg["lines_of_business"]
    files = sorted(path("raw").glob(cfg["file_pattern"]))
    if not files:
        raise FileNotFoundError(f"No files matching {cfg['file_pattern']} in {path('raw')}")

    frames = []
    for f in files:
        lob = lob_from_filename(f.name)
        if lob not in known:
            raise ValueError(f"Unknown line of business '{lob}' ({f.name}); add it to settings.yaml")
        df = pd.read_csv(f)
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{f.name} is missing columns: {sorted(missing)}")
        frames.append(df[EXPECTED_COLUMNS].assign(lob=lob, source_file=f.name))
        print(f"Read {f.name}: {len(df):,} rows")
    return pd.concat(frames, ignore_index=True)
