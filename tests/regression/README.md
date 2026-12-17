# Regression harness

End-to-end tests that compare `jitr` against committed outputs of two
independent codes:
- [Frescox](https://github.com/LLNL/Frescox): cases F1–F14;
- [TALYS](https://github.com/arjankoning1/talys) 2.2, which uses ECIS: cases T1–T4.

The [regression-tests page](../../docs/regression-tests.md) has the case
table. Pytest reads only committed files, so CI needs neither code.

```bash
uv run pytest tests/regression/
```

## Cases

| Cases | Code | Reaction | Observables |
|-------|------|----------|-------------|
| F1–F5 | Frescox | p + `78Ni` elastic, 6.9–200 MeV | dσ/dΩ |
| F6–F8 | Frescox | n + `78Ni` elastic, 49.35–200 MeV | dσ/dΩ |
| F9, F10 | Frescox | `48Ca(p,n)48Sc(IAS)`, 25 and 35 MeV | dσ/dΩ |
| F11, F12 | Frescox | d + `58Ni` elastic, 22 and 56 MeV | dσ/dΩ, iT11, T20, T21, T22 |
| F13, F14 | Frescox | the same without spin-orbit | dσ/dΩ, and all T_kq = 0 |
| T1–T4 | TALYS/ECIS | n, p + `120Sn` elastic, JLM/JLMB, 10 MeV | dσ/dΩ, Ay |

## Layout

```
manifest.json            the active cases (conftest.py parametrizes over it)
_readers.py              loads a case: CSV + JSON, checks headers and tolerances
_builders.py             builds the jitr workspace and potential for a case
test_regression.py       one test per case: every CSV column within tolerance
test_readers.py          the reader rejects a tolerance without a CSV column
test_talys_reference.py  TALYS parser, the committed outputs and the JLM diagnosis
tolerance_usage.py       prints how much of each tolerance a case uses
frescox/
  inputs/                Frescox decks (and the (p,n) form factors)
  outputs/               Frescox output the references were parsed from
  reference/             <case>.csv (θ_cm, dσ/dΩ[, T_kq]) and <case>.json
  tools/parse_frescox.py
  README.md              decks, conventions, and how to regenerate
talys/
  inputs/                TALYS inputs and energy files
  outputs/<case>/        the TALYS/ECIS files behind each reference (below)
  reference/             <case>.csv (θ_cm, dσ/dΩ, Ay) and <case>.json
  tools/parse_talys.py
  README.md              the TALYS cases, and how to regenerate
```

Each case's JSON gives the reaction, kinematics, potential and matching
(`a`, `lmax`, `nbasis`) for the builder. It also gives the tolerances, one
`{rtol, atol}` per CSV column. `reference_run` records the code version,
the output file and the parser flags. The optional `tolerance_notes` field
explains any tolerance that is looser than numerical precision, and a
failing assertion prints it.

The Frescox outputs of F1–F3 come from the Frescox website example
(`reference_run.source_url`); all other outputs are committed.

## Tolerance policy

Each tolerance is about twice the largest observed error, rounded up on a
1-2-5 scale. A tolerance is never loosened by this rule, and no case uses
more than 60% of its tolerance. The rest of the agreement comes from
precision limits that are understood:

- **Frescox dσ/dΩ:** rtol is 0.001–0.02, set by the Frescox deck's step
  size and printed precision.
  - F9, F10 ((p,n)): 1e-3.
  - F11, F12 (deuteron T_kq): atol 1e-4 to 1e-3, against Frescox's 5
    printed decimals.
- **F5/F8 (200 MeV):** an absolute floor of 2e-6 mb/sr. At back angles,
  below about 1e-5 mb/sr (1e-8 of the forward peak), Frescox's values are
  its own numerical floor. jitr's values there are converged to 4 digits.
- **F13/F14:** with no spin-orbit, every T_kq vanishes. This is a null
  check at atol 1e-5.
- **T1–T4 (TALYS):** 1–2% in dσ/dΩ and 0.005–0.01 in Ay.
  - The builder reproduces two TALYS choices, listed in each JSON as
    `optical_potential.talys_conventions`:
    - TALYS's JLM folding integrates the density 0.01 fm inside its
      tabulated radius (`momjlmecis.f`);
    - ECIS uses a uniform-sphere Coulomb potential for protons.
  - Without them, jitr's folded JLM differs from TALYS by about 4% in
    dσ/dΩ for neutrons.
  - `test_ecis_potential_through_jitr_solver` puts TALYS's own tabulated
    potential through jitr's solver and agrees to 0.5%, which rules out
    the solver and the kinematics.

## Tests in `test_talys_reference.py`

- **Parser:** reads a YANDF angular distribution.
- **Committed outputs:** parsing `talys/outputs/<case>/` reproduces every
  reference CSV byte for byte, so the references can be checked without
  TALYS.
- **Solver isolation:** solves the ECIS deck's tabulated potential
  (`ecisinc.inp`, read by `read_ecis_potential`) with jitr.
- **The convention gap:** without `talys_conventions`, T1 still shows the
  documented 3–5% gap. If a change to the JLM folding moves it, this test
  says so.
- **Spin-orbit sign:** the JLMB spin-orbit has the same sign as KD03's, and
  gives a correlated Ay.

## Design notes

- Frescox cases use integer-AMU masses (`m = A × AMU`) and classical
  kinematics, as the decks do. TALYS cases use relativistic kinematics.
- The builder gives neutral projectiles no Coulomb term; the JSON
  reaction stays physically literal.
- The (p,n) cases build `jitr.xs.quasielastic_pn.Workspace`:
  - Both channels take their lab energy from the deck, so jitr and Frescox
    see the same kinematics rather than jitr's Q-value tables.
  - `U1_central` is jitr's default isovector difference, which is what the
    deck's tabulated form factor holds.
  - `U1_spin_orbit` is zero, because a Frescox `KIND=1` form factor is
    central only.

## Regenerating

See `frescox/README.md` and `talys/README.md`. After regenerating, run the
suite and update `tolerances` and `tolerance_notes` if the observed errors
changed. `uv run python -m tests.regression.tolerance_usage [case_id ...]`
prints the fraction of its tolerance each case uses, at its worst angle.
