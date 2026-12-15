"""Pre-registered calibration report: python calibrate.py [--config config/calibrated.yaml]

Writes runs/<YYYYMMDD-HHMM>_<run_name>_calibration/calibration.md and .json. Run it before
the experiments: if any target fails, stop there; no tuning."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from leakage import calibration, reporting  # noqa: E402
from leakage.config import load_config, network_from_config, rel, resolve  # noqa: E402


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/calibrated.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    net = network_from_config({**cfg, "data": {**cfg["data"], "hurdle_scale": 1.0}})   # published hurdles
    targets = json.loads((resolve(cfg["data"]["dir"]) / "targets.json").read_text(encoding="utf-8"))
    run_dir = reporting.new_run_dir({**cfg, "run_name": f"{cfg['run_name']}_calibration"})
    run_dir.joinpath("tables").rmdir()
    run_dir.joinpath("figures").rmdir()
    report = calibration.run(net, cfg, targets)
    calibration.write(report, run_dir, net.label)
    if report.get("estimate"):
        print(f"Estimated trade-friction scale k = {report['estimate']['k']:.3f}")
    print(("PASS" if report["passed"] else "FAIL") + f": see {rel(run_dir)}/calibration.md")
    return run_dir


if __name__ == "__main__":
    main()
