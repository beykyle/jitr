from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from jitr.optical_potentials import kduq
from jitr.optical_potentials.potential_forms import coulomb_charged_sphere
from jitr.xs.coupled import Potential
from tests.regression._builders import build_case
from tests.regression._readers import load_case
from tests.regression.talys.tools.parse_talys import (
    attach_ay,
    find_table,
    read_ecis_ay,
    read_ecis_potential,
    write_csv,
)

TALYS = Path(__file__).parent / "talys"
CASES = sorted(p.stem for p in (TALYS / "reference").glob("T*.json"))


def _talys_case(case: str):
    return load_case(
        {
            "case_id": case,
            "reference_code": "talys",
            "csv": f"talys/reference/{case}.csv",
            "json": f"talys/reference/{case}.json",
        }
    )


def _max_errors(xs, ref) -> tuple[float, float]:
    """Max relative dsdo error and max absolute Ay error against ``ref``."""
    dsdo = np.asarray(xs.dsdo[0])
    Ay = np.asarray(xs.Ay[0])
    return (
        float(np.max(np.abs(dsdo - ref.dsdo) / ref.dsdo)),
        float(np.max(np.abs(Ay - ref.observables["Ay"]))),
    )


def test_parse_talys_reads_yandf_angular_distribution_direct_column() -> None:
    lines = [
        "# header:",
        "##     Angle           xs           Direct        Compound",
        "##     [deg]         [mb/sr]        [mb/sr]        [mb/sr]",
        "   0.000000E+00   6.327864E+03   6.327860E+03   3.893764E-03",
        "   2.000000E+00   6.263124E+03   6.263120E+03   3.870623E-03",
    ]

    columns, rows = find_table(lines, "direct")

    assert columns == ["angle", "xs", "direct", "compound"]
    assert rows == [(0.0, 6327.86), (2.0, 6263.12)]


def test_talys_jlmb_reference_loads_cleanly() -> None:
    ref = load_case(
        {
            "case_id": "T2_jlmb_elastic",
            "reference_code": "talys",
            "csv": "talys/reference/T2_jlmb_elastic.csv",
            "json": "talys/reference/T2_jlmb_elastic.json",
        }
    )

    assert ref.case_id == "T2_jlmb_elastic"
    assert ref.reference_code == "talys"
    assert ref.observable_type == "elastic"
    assert ref.theta_cm_rad.shape == ref.dsdo.shape
    assert ref.theta_cm_rad.size == 91  # full 0-180 deg; spin-orbit included
    assert ref.metadata["optical_potential"]["kind"] == "jlm"
    assert ref.metadata["optical_potential"]["variant"] == "jlmb"


def test_jlmb_spin_orbit_matches_kduq_sign() -> None:
    """The JLMB spin-orbit form has the sign and l.sigma normalization of a
    Thomas term: A_y follows KD03 for n + 120Sn at 10 MeV, and the form is
    negative at the nuclear surface like KD03's spin-orbit."""
    ref = load_case(
        {
            "case_id": "T2_jlmb_elastic",
            "reference_code": "talys",
            "csv": "talys/reference/T2_jlmb_elastic.csv",
            "json": "talys/reference/T2_jlmb_elastic.json",
        }
    )
    built = build_case(ref)
    ws = built.workspace
    jlmb = built.xs_kwargs["potential"]

    r = np.asarray(ws.r)
    central, spin_orbit, _ = kduq.KDUQ((1, 0)).evaluate(
        r, ws.reaction, ws.kinematics, *kduq.get_kd03((1, 0))
    )
    central = np.asarray(central).reshape(-1, r.size)[0]
    spin_orbit = np.asarray(spin_orbit).reshape(-1, r.size)[0]

    surface = np.argmin(np.abs(r - 1.2 * 120 ** (1 / 3)))
    assert spin_orbit.real[surface] < 0
    assert jlmb.spin_orbit.real[surface] < 0

    Ay_kd = np.asarray(
        ws.xs(potential=Potential(central=central, spin_orbit=spin_orbit)).Ay[0]
    )
    Ay_jlmb = np.asarray(ws.xs(potential=jlmb).Ay[0])
    assert np.corrcoef(Ay_jlmb, Ay_kd)[0, 1] > 0.8


@pytest.mark.parametrize("case", CASES)
def test_committed_talys_outputs_reproduce_the_references(case, tmp_path) -> None:
    """Parsing the committed TALYS/ECIS outputs as the README describes gives
    each reference CSV byte for byte."""
    metadata = json.loads((TALYS / "reference" / f"{case}.json").read_text())
    run = metadata["reference_run"]
    outputs = TALYS / "outputs" / case
    _, rows = find_table(
        (outputs / run["output_file"]).read_text().splitlines(), run["column"]
    )
    if metadata["reaction"]["projectile"]["Z"]:
        rows = [row for row in rows if row[0] >= 1]  # --min-angle 1
    rows = attach_ay(
        rows, read_ecis_ay((outputs / run["ay_file"]).read_text().splitlines())
    )
    write_csv(tmp_path / "out.csv", metadata, rows)
    expected = (TALYS / "reference" / f"{case}.csv").read_text()
    assert (tmp_path / "out.csv").read_text() == expected


@pytest.mark.parametrize("case", CASES)
def test_ecis_potential_through_jitr_solver(case) -> None:
    """TALYS's own tabulated potential (the ECIS deck) solved by jitr gives
    TALYS's observables: the solver, kinematics and Ay convention agree, so
    any end-to-end difference lies in how the potential is built.

    ECIS reads ``scale * form`` as attractive-positive; its spin-orbit form
    multiplies ``l.s`` where jitr's multiplies ``2 l.s``, hence ``-2``."""
    ref = _talys_case(case)
    run = ref.metadata["reference_run"]
    deck = (TALYS / "outputs" / case / run["ecis_input"]).read_text().splitlines()
    blocks = read_ecis_potential(deck)
    ws = build_case(ref).workspace
    r = np.asarray(ws.r)

    def term(k):
        b = blocks[k]
        return b["scale"] * np.interp(r, b["r"], b["form"], right=0.0)

    coulomb = None
    if ref.metadata["reaction"]["projectile"]["Z"]:
        Z, r0 = blocks[7]["params"]
        A = ref.metadata["reaction"]["target"]["A"]
        coulomb = coulomb_charged_sphere(r, Z, r0 * A ** (1 / 3))
    potential = Potential(
        central=-(term(1) + 1j * term(2)),
        spin_orbit=-2 * (term(5) + 1j * term(6)),
        coulomb=coulomb,
    )
    dsdo_err, Ay_err = _max_errors(ws.xs(potential), ref)
    # observed: neutrons 0.42% / 0.0036, protons 0.21% / 0.0007
    assert dsdo_err < 0.01
    assert Ay_err < 0.01


def test_talys_conventions_explain_the_gap() -> None:
    """Without the TALYS conventions (its 0.01 fm folding-grid shift), jitr's
    folded JLM differs from TALYS by the ~4% that the T1/T2 references once
    needed a 5% tolerance for; with them, by <1%."""
    ref = _talys_case("T1_jlm_elastic")
    plain = copy.deepcopy(ref)
    del plain.metadata["optical_potential"]["talys_conventions"]
    for case, low, high in [(ref, 0.0, 0.01), (plain, 0.03, 0.05)]:
        built = build_case(case)
        dsdo_err, _ = _max_errors(built.workspace.xs(**built.xs_kwargs), ref)
        assert low <= dsdo_err < high
