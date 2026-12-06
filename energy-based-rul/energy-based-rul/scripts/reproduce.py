"""Reproduce the full study (all subsets, all seeds, figures and HTML report).

Equivalent to ``python -m energy_rul`` after ``pip install -e .``; this wrapper also works
without installing the package. All command-line options are passed through, e.g.:

    python scripts/reproduce.py                    # full study, ~1.5 h per CPU core (see README)
    python scripts/reproduce.py --quick            # 1-2 minute smoke test
    python scripts/reproduce.py --datasets FD001   # a single subset
    python scripts/reproduce.py --refigures        # redraw figures from saved results
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_rul.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
