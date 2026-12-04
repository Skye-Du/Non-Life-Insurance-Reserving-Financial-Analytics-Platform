"""Executive-summary messages: wording follows the data in both directions (no database needed)."""
import pandas as pd

from reserving_platform.reporting import executive as ex


def roll(pyd_a=-50.0, pyd_b=-10.0):
    return pd.DataFrame({"line": ["Line A", "Line B"], "opening_reserve": [1000.0, 500.0],
                         "closing_reserve": [1100.0, 520.0], "prior_year_development": [pyd_a, pyd_b],
                         "pyd_pct_opening": [pyd_a / 1000, pyd_b / 500]})


def test_movement_release_vs_strengthening():
    released = ex.reserve_movement(roll(), 2007)
    assert "released" in released.title and "favourable on every line" in released.text
    assert "releasing $60k" in released.text
    strengthened = ex.reserve_movement(roll(30.0, 20.0), 2007)
    assert "strengthened" in strengthened.title and "adverse on every line" in strengthened.text
    mixed = ex.reserve_movement(roll(-30.0, 20.0), 2007)
    assert "favourable on 1 of 2 lines" in mixed.text


def test_adequacy_redundant_vs_deficient():
    adq = pd.DataFrame({"line": ["A", "B"], "booked_reserve": [100.0, 200.0],
                        "hindsight_reserve": [90.0, 180.0], "reserve_runoff_pct": [0.10, 0.10]})
    assert "redundant" in ex.reserve_adequacy(adq, 2007).title
    deficient = adq.assign(hindsight_reserve=[120.0, 240.0], reserve_runoff_pct=[-0.2, -0.2])
    m = ex.reserve_adequacy(deficient, 2007)
    assert "deficient" in m.title and "deficient on every line" in m.text and m.figure == "20.0%"


def _backtest(errors: dict) -> pd.DataFrame:
    rows = [{"line": line, "method": method, "valuation_year": v, "reserve_error_pct": err}
            for (line, method), err in errors.items() for v in (2006, 2007)]
    return pd.DataFrame(rows)


def test_methods_single_winner_and_mixed():
    one = ex.method_performance(_backtest({("A", "chain_ladder"): 0.01, ("A", "cape_cod"): 0.2,
                                           ("B", "chain_ladder"): 0.02, ("B", "cape_cod"): -0.3}))
    assert one.text.startswith("Chain ladder was the most accurate method on every line")
    assert one.figure == "30.0%" and "Cape Cod on B" in one.figure_label
    mixed = ex.method_performance(_backtest({("A", "chain_ladder"): 0.01, ("A", "cape_cod"): 0.2,
                                             ("B", "chain_ladder"): 0.5, ("B", "cape_cod"): 0.1}))
    assert mixed.text.startswith("No single method is best: chain ladder and Cape Cod were each the most "
                                 "accurate on 1 line,")
    assert set(mixed.data.label) == {"chain ladder", "Cape Cod"}


def test_uncertainty_verdicts():
    cov = lambda c: pd.DataFrame({"line": ["A"], "coverage_90": [c], "n_triangles": [10]})  # noqa: E731
    assert "too narrow" in ex.uncertainty(cov(0.5)).title
    assert "about right" in ex.uncertainty(cov(0.9)).title


def test_watch_item_picks_largest_deviation_and_contrast():
    ave = pd.DataFrame({"line": ["Line A", "Line A", "Line B", "Line B"],
                        "value_type": ["paid", "incurred", "paid", "incurred"],
                        "ae_ratio": [1.1, 1.05, 0.6, 0.9]})
    exc = pd.DataFrame({"severity": ["high", "high", "medium"]})
    m = ex.watch_item(ave, roll(), exc, 2007)
    assert "Line B" in m.title and "slower" in m.title and m.figure == "0.60"
    assert "2 high-severity" in m.text
    faster = ex.watch_item(ave.assign(ae_ratio=[1.7, 1.2, 1.0, 1.0]), roll(), exc, 2007)
    assert "faster" in faster.title and "were released" in faster.text      # release despite fast emergence


def test_markdown_export_contains_every_message():
    msgs = [ex.reserve_movement(roll(), 2007), ex.uncertainty(
        pd.DataFrame({"line": ["A"], "coverage_90": [0.5], "n_triangles": [4]}))]
    md = ex.to_markdown(msgs, [("Booked reserve", "$1.6m", None)], 2007, "Approved text.")
    assert md.count("\n## ") == 3 and "Approved text." in md and "**Booked reserve:** $1.6m" in md
