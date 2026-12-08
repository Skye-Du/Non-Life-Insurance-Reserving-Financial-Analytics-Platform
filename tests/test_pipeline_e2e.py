"""End-to-end: synthetic CSVs -> ETL -> models -> close pack -> dashboard pages, in a temporary folder.

Needs no CAS data and no API key, so it runs in CI. Marked `e2e`; skip locally with `pytest -m "not e2e"`.
"""
import glob

import pytest

from reserving_platform.config import PROJECT_ROOT, get_settings

from synthetic import write_raw_files

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("platform")
    mp = pytest.MonkeyPatch()
    for key, sub in (("RAW", "raw"), ("PROCESSED", "processed"), ("INTERIM", "interim"), ("REPORTS", "reports")):
        mp.setenv(f"RESERVING_PATH_{key}", str(tmp / sub))
    mp.setenv("RESERVING_PATH_DATABASE", str(tmp / "processed" / "test.duckdb"))
    write_raw_files(tmp / "raw")

    from reserving_platform.close.pack import build_close_pack, save_close_pack
    from reserving_platform.etl.pipeline import run as run_etl
    from reserving_platform.modelling.run_models import run as run_models

    run_etl()
    results = run_models()
    pack = build_close_pack(get_settings()["close"]["close_year"])
    save_close_pack(pack)
    yield {"tmp": tmp, "results": results, "pack": pack}
    mp.undo()


def test_database_is_in_temp_folder(pipeline):
    assert (pipeline["tmp"] / "processed" / "test.duckdb").exists()
    assert not str(pipeline["tmp"]).startswith(str(PROJECT_ROOT / "data"))


def test_etl_flags_incomplete_company(pipeline):
    from reserving_platform.database.connection import query
    flagged = query("SELECT COUNT(*) AS n FROM dim_company WHERE dq_incomplete_triangle").n.item()
    assert flagged == 2                                   # one per line, by construction


def test_models_cover_every_method_and_valuation(pipeline):
    res = pipeline["results"]
    assert set(res.method) == {"chain_ladder", "bornhuetter_ferguson", "cape_cod", "mack",
                               "gradient_boosting", "ml_blend"}
    assert set(res.valuation_year) == set(get_settings()["modelling"]["valuation_years"])
    companies = res.query("level == 'company'")[["lob", "grcode"]].drop_duplicates()
    assert len(companies) == 10                           # 2 lines x 5 eligible companies


def test_close_rollforward_reconciles_to_booked_reserves(pipeline):
    from reserving_platform.database.connection import query
    y = get_settings()["close"]["close_year"]
    roll = pipeline["pack"]["close_rollforward"].query("level == 'industry'").set_index("lob")
    booked = query(f"""
        SELECT f.lob, SUM(incurred_loss - cum_paid_loss) AS r FROM fact_loss_development f
        JOIN dim_company c USING (lob, grcode)
        WHERE calendar_year = {y} AND NOT c.dq_incomplete_triangle GROUP BY 1
    """).set_index("lob").r
    assert (roll.closing_reserve - booked).abs().max() < 1e-6


def test_assistant_catalog_and_sandbox(pipeline):
    from reserving_platform.assistant.catalog import build_catalog
    from reserving_platform.assistant.sql_guard import run_readonly
    assert "model_reserve_results" in build_catalog()
    df, _ = run_readonly("SELECT COUNT(*) AS n FROM fact_loss_development")
    assert df.n.item() > 0


@pytest.mark.parametrize("page", ["dashboard/app.py"] + sorted(
    p.replace(str(PROJECT_ROOT) + "/", "") for p in glob.glob(str(PROJECT_ROOT / "dashboard/pages/*.py"))))
def test_dashboard_page_renders(pipeline, page, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "dashboard"))
    at = AppTest.from_file(str(PROJECT_ROOT / page), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]


def test_blend_weights_are_valid_and_projections_stored(pipeline):
    from reserving_platform.database.connection import query
    w = query("SELECT valuation_year, lob, value_type, age_bucket, SUM(weight) AS s, MIN(weight) AS lo "
              "FROM model_blend_weights GROUP BY ALL")
    assert (w.s - 1).abs().max() < 1e-9 and (w.lo >= 0).all()
    assert set(w.valuation_year) == set(get_settings()["modelling"]["valuation_years"])
    proj = query("SELECT DISTINCT method FROM model_ml_projections")
    assert set(proj.method) == {"gradient_boosting", "ml_blend"}


def test_close_pack_scores_anomalies_and_hindsight_check_runs(pipeline):
    from reserving_platform.close.anomaly import hindsight_check
    anom = pipeline["pack"]["close_anomalies"]
    assert len(anom) == 10 and anom.anomaly_score.notna().all()      # every eligible company is scored
    check = hindsight_check([get_settings()["close"]["close_year"]])
    assert set(check.group) == {"Flagged by anomaly model", "High-severity rule exception", "Neither"}


def test_deep_triangle_results_reach_backtest_and_survive_model_rerun(pipeline, monkeypatch):
    from reserving_platform.modelling import deep_triangle as dt
    if not dt.torch_available():
        pytest.skip("PyTorch not installed")
    from reserving_platform.database.connection import query
    from reserving_platform.modelling.run_models import run as run_models
    monkeypatch.setattr(dt, "_cfg", lambda: {**dt.DEFAULTS, "hidden": 8, "epochs": 20, "n_models": 1})
    dt.run()
    n = query("SELECT COUNT(*) AS n FROM mart_backtest WHERE method = 'deep_triangle'").n.item()
    assert n > 0
    run_models()                                     # make model must not drop the DeepTriangle rows
    assert query("SELECT COUNT(*) AS n FROM mart_backtest WHERE method = 'deep_triangle'").n.item() == n
