"""Smoke test: python run.py on a coarse copy of config/base.yaml produces every output."""
import importlib.util
import json

import yaml

from conftest import ROOT


def load_run_module():
    spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def coarse_config(tmp_path):
    with open(ROOT / "config" / "base.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["run_name"] = "smoke"
    cfg["outputs"]["dir"] = str(tmp_path / "runs")
    cfg["outputs"]["dpi"] = 60
    ex = cfg["experiments"]
    ex["price_sweep"]["prices"] = {"start": 0, "stop": 100, "step": 50}
    ex["default_rate_sweep"]["rates"] = {"start": 0.0, "stop": 1.2, "step": 0.2}
    ex["default_rate_sweep"]["reshuffle_shares"] = [0.0, 1.0]
    ex["robustness"]["factors"] = {"gas_price": [0.7, 1.0], "line_capacity": [1.5]}
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_run_py_produces_all_outputs(tmp_path):
    run = load_run_module()
    run_dir = run.main(["--config", str(coarse_config(tmp_path))])
    for name in ("config.yaml", "data_manifest.json", "validation.json", "paper_numbers.json",
                 "summary.md"):
        assert (run_dir / name).exists(), name
    tables = {p.stem for p in (run_dir / "tables").glob("*.csv")}
    assert {"regime_compare", "table_a_clh", "price_sweep", "mer_profile", "default_rate_sweep",
            "d_star", "robustness"} <= tables
    figs = {p.stem.split("_")[0] for p in (run_dir / "figures").glob("*.png")}
    assert {"F1", "F2", "F3", "F4", "F4E", "F5", "F6"} <= figs
    nums = json.loads((run_dir / "paper_numbers.json").read_text(encoding="utf-8"))
    assert nums["data_label"] == "Stylized data, illustrative only"
    assert nums["e0.all_ok"] is True
    for key in ("e1.ca_only.leakage_clh_pct", "e1.first_deliverer_d0p428_phi1.reshuffling_clh_pct",
                "e3.mer_import_weighted", "e4.tau50.phi0.d_star_lo", "e4.tau50.phi0.gap_closed",
                "e5.d_star_range"):
        assert key in nums, key
    latest = (tmp_path / "runs" / "LATEST.txt").read_text(encoding="utf-8").strip()
    assert latest.endswith(run_dir.name)
    assert "Stylized data, illustrative only" in (run_dir / "summary.md").read_text(encoding="utf-8")
