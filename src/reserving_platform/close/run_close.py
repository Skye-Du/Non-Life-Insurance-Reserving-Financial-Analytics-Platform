"""Build the year-end close pack, optionally with AI commentary.

python -m reserving_platform.close.run_close [--year 2007] [--commentary] [--dry-run] [--skip-hindsight]

Also re-checks the anomaly model against hindsight over every close year with model results
(table close_anomaly_validation), unless --skip-hindsight.
"""
import argparse

from reserving_platform.close.anomaly import hindsight_check
from reserving_platform.close.commentary import CommentaryError, generate_commentary
from reserving_platform.close.pack import build_close_pack, save_close_pack
from reserving_platform.config import get_settings
from reserving_platform.database.connection import get_connection
from reserving_platform.reporting.kpis import valuation_years


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=get_settings()["close"]["close_year"])
    p.add_argument("--commentary", action="store_true", help="draft AI commentary (needs Anthropic credentials)")
    p.add_argument("--dry-run", action="store_true", help="write the AI prompt to reports/output, no API call")
    p.add_argument("--skip-hindsight", action="store_true", help="skip the anomaly model's hindsight check")
    args = p.parse_args()

    pack = build_close_pack(args.year)
    save_close_pack(pack)
    ex = pack["close_exceptions"]
    print(f"Close pack {args.year}: {len(ex)} exceptions ({(ex.severity == 'high').sum()} high, "
          f"{(ex.rule == 'ANOMALY').sum()} anomalies)")

    if not args.skip_hindsight:
        last = get_settings()["etl"]["valuation_year"]
        years = [v + 1 for v in valuation_years() if v + 1 <= last]
        check = hindsight_check(years)
        with get_connection() as con:
            con.register("tmp_df", check)
            con.execute("CREATE OR REPLACE TABLE close_anomaly_validation AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
        print(f"Anomaly hindsight check over close years {years[0]}-{years[-1]} saved")

    if args.commentary or args.dry_run:
        try:
            rec = generate_commentary(pack, dry_run=args.dry_run)
        except CommentaryError as e:
            raise SystemExit(f"Commentary not generated: {e}") from e
        if args.dry_run:
            print(f"Prompt written to {rec['prompt_file']} ({rec['n_facts']} facts)")
        else:
            print(f"Commentary {rec['commentary_id']}: {rec['status']} after {rec['attempts']} attempt(s), "
                  f"{rec['input_tokens']:,} in / {rec['output_tokens']:,} out tokens")


if __name__ == "__main__":
    main()
