"""Build data/calibrated/ from public data.

    python build_data.py --year 2023                  # 4 seasonal representative days
    python build_data.py --year 2023 --days monthly   # 12 monthly days -> data/calibrated_monthly/
    python build_data.py --year 2022                  # another year -> data/calibrated_2022/

Raw downloads are cached in data/raw/ (git-ignored); sources.json records each file's URL
and sha256, so a rebuild from the cache gives the same files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from leakage.build.assemble import build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--days", choices=["seasonal", "monthly"], default="seasonal")
    args = ap.parse_args()
    name = "calibrated" if args.days == "seasonal" else "calibrated_monthly"
    if args.year != 2023:
        name += f"_{args.year}"
    out = ROOT / "data" / name
    report = build(args.year, args.days, ROOT / "data" / "raw", out,
                   ROOT / "data" / "calibrated" / "sources.json")
    print(f"Wrote {out.relative_to(ROOT).as_posix()}/ "
          f"({report['year']}, {args.days}); see build_report.json and targets.json there.")


if __name__ == "__main__":
    main()
