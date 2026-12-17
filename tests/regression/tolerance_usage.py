"""Print how much of its tolerance each regression case uses.

    uv run python -m tests.regression.tolerance_usage [case_id ...]

A column's usage is ``max |jitr - reference| / (atol + rtol |reference|)``,
the fraction of the tolerance spent at the worst angle (1 fails). Keep every
case below about 0.6 when setting tolerances (see README.md).
"""

from __future__ import annotations

import json
import sys

import numpy as np

from tests.regression._builders import build_case
from tests.regression._readers import ROOT, load_case


def usage(case) -> dict[str, tuple[float, float]]:
    """``{column: (fraction of tolerance used, angle in degrees)}``."""
    ref = load_case(case)
    computed = build_case(ref).observables()
    columns = {"dsdo_mb_per_sr": (ref.dsdo, ref.tolerance)}
    columns |= {k: (v, ref.tolerances[k]) for k, v in ref.observables.items()}
    out = {}
    for name, (expected, tol) in columns.items():
        error = np.abs(np.asarray(computed[name]) - expected)
        used = error / (tol["atol"] + tol["rtol"] * np.abs(expected))
        worst = int(np.argmax(used))
        out[name] = (float(used[worst]), float(np.degrees(ref.theta_cm_rad[worst])))
    return out


def main(case_ids: list[str]) -> None:
    for case in json.loads((ROOT / "manifest.json").read_text()):
        if case_ids and case["case_id"] not in case_ids:
            continue
        cols = usage(case)
        text = ", ".join(f"{k} {u:.2f} @ {a:.0f} deg" for k, (u, a) in cols.items())
        print(f"{case['case_id']}: {text}")


if __name__ == "__main__":
    main(sys.argv[1:])
