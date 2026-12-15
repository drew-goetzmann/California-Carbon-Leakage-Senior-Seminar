"""Download raw source files once into data/raw/<year>/ and record where each came from.

`sources.json` keeps, for every file: the URL, its sha256, its size, and the date it was
first retrieved. A cached file is never downloaded again and its entry is never rewritten,
so rebuilding data/calibrated/ from the cache is byte-identical.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

USER_AGENT = "carbon-leakage-capstone/0.2 (academic research; python urllib)"

# Raw files for each data year. Keys name the file in data/raw/<year>/.
SOURCES = {
    2023: {
        "egrid2023_data_metric_rev2.xlsx":
            "https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_metric_rev2.xlsx",
        "EIA930_BALANCE_2023_Jan_Jun.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2023_Jan_Jun.csv",
        "EIA930_BALANCE_2023_Jul_Dec.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2023_Jul_Dec.csv",
        "EIA930_INTERCHANGE_2023_Jan_Jun.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_INTERCHANGE_2023_Jan_Jun.csv",
        "EIA930_INTERCHANGE_2023_Jul_Dec.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_INTERCHANGE_2023_Jul_Dec.csv",
        "f923_2023.zip":
            "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2023.zip",
    },
    2022: {
        "egrid2022_data_metric.xlsx":
            "https://www.epa.gov/system/files/documents/2024-01/egrid2022_data_metric.xlsx",
        "EIA930_BALANCE_2022_Jan_Jun.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2022_Jan_Jun.csv",
        "EIA930_BALANCE_2022_Jul_Dec.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2022_Jul_Dec.csv",
        "EIA930_INTERCHANGE_2022_Jan_Jun.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_INTERCHANGE_2022_Jan_Jun.csv",
        "EIA930_INTERCHANGE_2022_Jul_Dec.csv":
            "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_INTERCHANGE_2022_Jul_Dec.csv",
        "f923_2022.zip":
            "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2022.zip",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sources(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_sources(path: Path, sources: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(sources.items())), indent=2) + "\n", encoding="utf-8")


def fetch(name: str, url: str, raw_dir: Path, sources: dict) -> Path:
    """Return the cached file `raw_dir/name`, downloading it first if it isn't there."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / name
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
        tmp.replace(dest)
    if name not in sources:
        sources[name] = {"url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size,
                         "retrieved": dt.date.today().isoformat()}
    return dest


def fetch_all(year: int, raw_root: Path, sources_path: Path) -> dict[str, Path]:
    """Download (or reuse) every raw file for `year`; update sources.json for new files."""
    sources = load_sources(sources_path)
    paths = {name: fetch(name, url, raw_root / str(year), sources)
             for name, url in SOURCES[year].items()}
    save_sources(sources_path, sources)
    return paths
