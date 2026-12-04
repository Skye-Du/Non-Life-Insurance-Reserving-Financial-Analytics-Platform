"""Build the year-end close pack, optionally with AI commentary.

python -m reserving_platform.close.run_close [--year 2007] [--commentary] [--dry-run]
"""
import argparse

from reserving_platform.close.commentary import CommentaryError, generate_commentary
from reserving_platform.close.pack import build_close_pack, save_close_pack
from reserving_platform.config import get_settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=get_settings()["close"]["close_year"])
    p.add_argument("--commentary", action="store_true", help="draft AI commentary (needs Anthropic credentials)")
    p.add_argument("--dry-run", action="store_true", help="write the AI prompt to reports/output, no API call")
    args = p.parse_args()

    pack = build_close_pack(args.year)
    save_close_pack(pack)
    ex = pack["close_exceptions"]
    print(f"Close pack {args.year}: {len(ex)} exceptions ({(ex.severity == 'high').sum()} high)")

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
