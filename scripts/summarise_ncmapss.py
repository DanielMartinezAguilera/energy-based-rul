"""Summarise the original N-CMAPSS files (several GB each) into small tables per flight and minute.

    pip install -r requirements-data.txt
    python scripts/summarise_ncmapss.py --data "C:/path/to/the/h5/files" --out data/N-CMAPSS
    python scripts/summarise_ncmapss.py --data ... --out ... --subsets DS01 DS04

Reads each file in blocks, so it does not need much memory. The original files are not modified.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul_adapters import ncmapss  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with the .h5 files (subfolders are searched)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "N-CMAPSS", help="where to write the tables")
    ap.add_argument("--subsets", nargs="+", default=["DS01"], metavar="DSxx")
    a = ap.parse_args()
    for subset in a.subsets:
        start, path = time.time(), ncmapss.find(a.data, subset)
        print(f"{subset}: {path.name} ({path.stat().st_size / 1e9:.2f} GB)", flush=True)
        tables = ncmapss.summarise(path)
        facts = ncmapss.check(tables)
        ncmapss.save(tables, a.out, subset)
        (a.out / f"{subset}_facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(facts), f"\n  saved in {a.out} ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
