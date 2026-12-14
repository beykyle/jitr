# Regression tests

End-to-end tests compare `jitr` against committed outputs from Frescox and
TALYS. Reference CSVs are committed; neither external code is required in CI.

## Running

```bash
uv run pytest tests/regression/
```

## Frescox cases (F1–F14)

Cases against LLNL [Frescox](https://github.com/LLNL/Frescox): eight
elastic for p/n + `78Ni`, two quasi-elastic `(p,n)` to the isobaric
analog state of `48Ca`, and four deuteron (spin 1) elastic on `58Ni`. F11
and F12 also check the Madison-frame tensor analyzing powers
`iT11, T20, T21, T22` (see `tests/regression/frescox/README.md`); F13 and F14,
without a spin-orbit term, check that they all vanish.

| Case | Reaction | Projectile | E\_lab (MeV) | Source deck |
|------|----------|-----------|-------------|-------------|
| F1   | elastic | p | 6.9   | `B1-example-el.out` (block 1) |
| F2   | elastic | p | 11.0  | `B1-example-el.out` (block 2) |
| F3   | elastic | p | 49.35 | `B1-example-el.out` (block 3) |
| F4   | elastic | p | 100   | `B1-high-el.in` (block 1) |
| F5   | elastic | p | 200   | `B1-high-el.in` (block 2) |
| F6   | elastic | n | 49.35 | `B1_n-high-el.in` (block 1) |
| F7   | elastic | n | 100   | `B1_n-high-el.in` (block 2) |
| F8   | elastic | n | 200   | `B1_n-high-el.in` (block 3) |
| F9   | `48Ca(p,n)48Sc(IAS)` | p | 25 | `Ca48_pn_IAS_25MeV.in` |
| F10  | `48Ca(p,n)48Sc(IAS)` | p | 35 | `Ca48_pn_IAS_35MeV.in` |
| F11  | elastic + `T_kq` | d | 22 | `d_ni58-tensor-el.in` (block 1) |
| F12  | elastic + `T_kq` | d | 56 | `d_ni58-tensor-el.in` (block 2) |
| F13  | elastic, no spin-orbit | d | 22 | `d_ni58-noso-el.in` (block 1) |
| F14  | elastic, no spin-orbit | d | 56 | `d_ni58-noso-el.in` (block 2) |

F9 and F10 exercise `jitr.xs.quasielastic_pn` rather than
`jitr.xs.elastic`. Frescox does its own channel-spin algebra, so they are an
independent check on the spin-flip terms of the `(p,n)` amplitude, which the
elastic cases cannot see. jitR reproduces both to better than 1.3e-4 at every
angle.

## TALYS cases (T1–T4)

Four JLM/JLMB elastic-scattering cases against TALYS 2.2 for `120Sn` at
10 MeV:

| Case | Projectile | `jlmmode` | Notes |
|------|-----------|-----------|-------|
| T1   | n | 0 | standard JLMB normalization |
| T2   | n | 2 | stronger JLMB normalization |
| T3   | p | 0 | Coulomb code path |
| T4   | p | 2 | Coulomb + stronger normalization |

Each case checks dσ/dΩ and the analyzing power `Ay` from ECIS. jitr agrees
to 0.6% (n) and 0.4% (p) in dσ/dΩ once the builder reproduces two numerical
choices of TALYS: a 0.01 fm shift of the density grid in its JLM folding, and
ECIS's uniform-sphere Coulomb potential. Without them the neutron cases
differ by about 4%. TALYS's own tabulated potential, solved by jitr,
reproduces TALYS to 0.4%. See `tests/regression/talys/README.md`.

## Tolerances

Each tolerance is about twice the largest observed error, and every case
uses at most 60% of its tolerance. A tolerance that is looser than numerical
precision carries a `tolerance_notes` field in its JSON giving the reason.
`uv run python -m tests.regression.tolerance_usage` prints how much of its
tolerance each case uses.

```{toctree}
:maxdepth: 1
:caption: Harness details

../tests/regression/README
../tests/regression/frescox/README
../tests/regression/talys/README
```
