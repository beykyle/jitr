from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

# ECIS fixed-width floats with D exponents; fields can abut (2.00000D+00-9.77522D-03)
ECIS_FLOAT = re.compile(r"[-+]?\d+\.\d+D[-+]\d+")
# ECIS observable code for the analyzing power ("asym. or it11") of spin 1/2
ECIS_AY_CODE = "-2"
ANGLE_ATOL_DEG = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    parser.add_argument("--column", default="direct")
    parser.add_argument(
        "--ecis-ang",
        type=Path,
        default=None,
        help="TALYS incident.ang (a copy of ECIS's angular file); adds an Ay column",
    )
    parser.add_argument(
        "--min-angle",
        type=float,
        default=None,
        help="drop angles below this (deg), e.g. 1 to skip the Coulomb point at 0",
    )
    return parser.parse_args()


def find_table(
    lines: list[str], column: str
) -> tuple[list[str], list[tuple[float, float]]]:
    requested = column.lower()
    for index, line in enumerate(lines):
        normalized = line.lstrip("#").lower().split()
        if "angle" not in normalized or requested not in normalized:
            continue
        angle_index = normalized.index("angle")
        value_index = normalized.index(requested)
        rows: list[tuple[float, float]] = []
        for data_line in lines[index + 1 :]:
            if data_line.lstrip().startswith("#"):
                continue
            if not data_line.strip():
                break
            parts = data_line.split()
            if len(parts) <= max(angle_index, value_index):
                break
            try:
                rows.append((float(parts[angle_index]), float(parts[value_index])))
            except ValueError:
                break
        if rows:
            return normalized, rows
    raise ValueError(
        f"could not find a TALYS angular-distribution table with column {column!r}"
    )


def read_ecis_ay(lines: list[str]) -> list[tuple[float, float]]:
    """``(angle_deg, Ay)`` from the first ``<ang.dis.>`` block of an ECIS
    angular file (the incident-channel elastic distribution)."""
    rows: list[tuple[float, float]] = []
    in_block = False
    for line in lines:
        if line.startswith("<ang.dis.>"):
            if in_block:
                break
            in_block = True
            continue
        if not in_block or line.split()[:1] != [ECIS_AY_CODE]:
            continue
        angle, value = (
            float(v.replace("D", "E")) for v in ECIS_FLOAT.findall(line)[:2]
        )
        rows.append((angle, value))
    if not rows:
        raise ValueError("no analyzing-power rows (code -2) in the ECIS angular file")
    return rows


def attach_ay(
    rows: list[tuple[float, float]], ay_rows: list[tuple[float, float]]
) -> list[tuple[float, ...]]:
    """Append the ECIS Ay to each ``(angle, dsdo)`` row, matching angles."""
    out: list[tuple[float, ...]] = []
    for angle, dsdo in rows:
        matches = [ay for a, ay in ay_rows if abs(a - angle) <= ANGLE_ATOL_DEG]
        if len(matches) != 1:
            raise ValueError(f"no unique ECIS Ay at {angle} deg")
        out.append((angle, dsdo, matches[0]))
    return out


def write_csv(
    csv_out: Path, metadata: dict[str, object], rows: list[tuple[float, ...]]
) -> None:
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([f"# case_id: {metadata['case_id']}"])
        writer.writerow([f"# reference_code: {metadata['reference_code']}"])
        writer.writerow([f"# source_example: {metadata['source_example']}"])
        writer.writerow([f"# observable: {metadata['observable_type']}"])
        with_ay = len(rows[0]) == 3
        writer.writerow(
            ["theta_cm_deg", "dsdo_mb_per_sr"] + (["Ay"] if with_ay else [])
        )
        for angle_deg, dsdo, *ay in rows:
            writer.writerow(
                [f"{angle_deg:.6f}", f"{dsdo:.12e}"] + [f"{v:.5e}" for v in ay]
            )


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text())
    _, rows = find_table(args.output.read_text().splitlines(), args.column)
    if args.min_angle is not None:
        rows = [row for row in rows if row[0] >= args.min_angle]
    if args.ecis_ang is not None:
        rows = attach_ay(rows, read_ecis_ay(args.ecis_ang.read_text().splitlines()))
    write_csv(args.csv_out, metadata, rows)


if __name__ == "__main__":
    main()
