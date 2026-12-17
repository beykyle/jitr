# TALYS regression references

Four [TALYS](https://github.com/arjankoning1/talys) 2.2 elastic-scattering
cases for `120Sn` at 10 MeV are committed and active in the manifest.  All
adapt samples from `talys/samples/n-Sn120-omp-JLM/`.

| Case | Projectile | `jlmmode` | Source input |
|------|-----------|-----------|-------------|
| T1   | n | 0 | `inputs/T1_jlm_elastic.inp` |
| T2   | n | 2 | `inputs/T2_jlmb_elastic.inp` |
| T3   | p | 0 | `inputs/T3_jlmb_proton_elastic.inp` |
| T4   | p | 2 | `inputs/T4_jlmb2_proton_elastic.inp` |

All inputs enable `outangle y`, `fileelastic y` and `ecissave y`.

- **dσ/dΩ:** the parser reads the `direct` column of the
  `[np][np]0010.000ang.L00` YANDF file.
- **Ay:** read from `incident.ang`, TALYS's copy of the ECIS angular
  distribution for the incident channel. These are the code `-2` rows,
  "asym. or it11", in the Madison convention. TALYS keeps this file only
  with `ecissave y`.
- `Ay` checks the sign and strength of the JLMB spin-orbit term, to which
  dσ/dΩ is nearly blind.

## Committed outputs

`outputs/<case>/` holds the files each reference was made from:
- the YANDF file;
- `incident.ang`;
- `ecisinc.inp`, the ECIS input deck. It holds TALYS's JLM potential,
  tabulated on a 0.1 fm grid.

`test_committed_talys_outputs_reproduce_the_references` re-parses the
YANDF and `incident.ang` files and reproduces each CSV byte for byte.
`read_ecis_potential` reads the deck's blocks:
- 1 and 2: real and imaginary central;
- 5 and 6: spin-orbit;
- 7: Coulomb, `Z, r_c`.

ECIS reads the tabulated potential as `scale * form`, with positive meaning
attractive, and its spin-orbit form multiplies `l·s`.

## Why jitr and TALYS differ, and by how much

jitr's solver and kinematics are not the source of the difference.
`test_ecis_potential_through_jitr_solver` solves TALYS's own tabulated
potential with jitr and reproduces TALYS's dσ/dΩ to 0.4%, and Ay to 0.004.

The folded JLM potentials agree to 0.05% inside the nucleus but drift 1–2%
apart beyond 6 fm. The cause is TALYS's folding routine (`momjlmecis.f`,
`r(i)=(real(i)-.1d0)*dx`): it integrates the density tabulated at `r_i` at
`r_i − 0.01 fm`. For protons, ECIS also uses a uniform-sphere Coulomb
potential (`r_c = 1.21618 A^{1/3}` fm), where jitr folds the proton
density.

The JSONs ask the builder to reproduce both choices
(`optical_potential.talys_conventions`). With them, jitr agrees to 0.6%
(n) and 0.4% (p) in dσ/dΩ, and to 0.004 and 0.002 in Ay.

Without them, the neutron cases differ by 3.7% and 0.036, the gap the old
5% tolerance absorbed. For protons the two choices largely cancel.
`test_talys_conventions_explain_the_gap` keeps that gap documented.

## Building TALYS locally

```bash
git clone --depth=1 https://github.com/arjankoning1/talys.git ${PATH_TO_TALYS}
cd ${PATH_TO_TALYS}
make
```

The resulting executable is `${PATH_TO_TALYS}/source/talys`.

```
export PATH="${PATH_TO_TALYS}/source:$PATH"
which talys
```

should print the path to the executable.

## Regenerating a CSV reference

From a temporary work directory, with `REPO_ROOT` pointing to the repo root:

```bash
REPO_ROOT=/path/to/jitr
CASE=T2_jlmb_elastic          # change for each case
OUTPUT=nn0010.000ang.L00       # nn* for neutron, pp* for proton

cp "$REPO_ROOT"/tests/regression/talys/inputs/${CASE}.inp .
cp "$REPO_ROOT"/tests/regression/talys/inputs/${CASE}.energies .
talys < ${CASE}.inp > talys.out

uv run python "$REPO_ROOT"/tests/regression/talys/tools/parse_talys.py \
    --output "$OUTPUT" \
    --metadata "$REPO_ROOT"/tests/regression/talys/reference/${CASE}.json \
    --csv-out  "$REPO_ROOT"/tests/regression/talys/reference/${CASE}.csv \
    --column direct \
    --ecis-ang incident.ang
```

Substitute the appropriate `CASE` and `OUTPUT` filename for each of T1–T4.
For the proton cases (T3, T4) also pass `--min-angle 1`, which drops the
Coulomb-divergent 0° point. Then copy `$OUTPUT`, `incident.ang` and
`ecisinc.inp` into `outputs/${CASE}/`, so the committed outputs match.
