"""One-command pipeline: python run.py [--config config/base.yaml]

Runs E0-E5, writes runs/<YYYYMMDD-HHMM>_<run_name>/ (tables, figures, validation.json,
paper_numbers.json, summary.md) and runs/LATEST.txt."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from leakage import plots, reporting  # noqa: E402
from leakage.config import load_config, network_from_config, rel  # noqa: E402
from leakage.experiments import EXPERIMENTS, run_experiments  # noqa: E402


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/base.yaml")
    ap.add_argument("--only", nargs="*", choices=sorted(EXPERIMENTS),
                    help="run only these experiments (E0 'validate' included only if listed)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    net = network_from_config(cfg)
    run_dir = reporting.new_run_dir(cfg)
    print(f"Run folder: {rel(run_dir)}   ({net.label})")
    outs = run_experiments(net, cfg, only=args.only,
                           progress=lambda s: print(f"  [{time.perf_counter() - t0:5.1f}s] {s}", flush=True))
    print(f"  [{time.perf_counter() - t0:5.1f}s] figures")
    figs = plots.make_all(plots.Figures(run_dir / "figures", cfg, net.label, run_dir.name, net.days),
                          outs, cfg)
    nums = reporting.write_run(run_dir, cfg, net, outs, time.perf_counter() - t0, figs)
    print(f"Done in {nums['runtime_s']} s: {len(figs)} figures, "
          f"{sum(len(o.tables) for o in outs.values())} tables. See {rel(run_dir)}/summary.md")
    if nums.get("e0.all_ok") is False:
        print("WARNING: runtime checks failed; see validation.json")
    return run_dir


if __name__ == "__main__":
    main()
