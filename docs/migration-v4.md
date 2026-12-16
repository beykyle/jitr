# Migrating to jitr v4

jitr v4 replaces the numba engine with a JAX R-matrix core organized by
$J^\pi$ blocks. Workspaces take any number of energies at once, results are
differentiable with `jax.grad`, and the same code runs on GPUs. This page maps
the v3 API onto v4.

## Conventions that changed everywhere

- **Energy first, never squeezed.** Every result has a leading energy axis,
  also for a single energy: `xs.dsdo` has shape `(NE, Nθ)`, integrated cross
  sections `(NE,)`. A single-energy workspace has `NE = 1`, so use
  `xs.dsdo[0]`.
- **One workspace for an energy grid.** Pass arrays to
  `reaction.kinematics(np.array([...]))`. The radial mesh `ws.r` is the same
  for every energy, so choose the channel radius and `nbasis` for the largest
  `k`. `jitr.utils.suggest_lmax(kin.k, channel_radius_fm)` replaces the old
  early-exit tolerances (`smatrix_abs_tol`, `tmatrix_abs_tol`), which are gone.
- **Potentials** are arrays on `ws.r`: local `(N,)` or energy-dependent
  `(NE, N)`. The built-in optical potentials (KDUQ, CHUQ, WLH, DOM, local)
  evaluated with the workspace kinematics return `(NE, N)` terms directly:
  `Potential(*model(ws.r, reaction, ws.kinematics, *params))`; nonlocal `(N, N)` or `(NE, N, N)` evaluated on
  `np.meshgrid(ws.r, ws.r, indexing="ij")`. An optional leading `l` axis,
  `(L, NE, N[, N])`, makes a form `l`-dependent.
- **Compilation.** The first call of a workspace compiles (about half a
  second). Build the workspace once, in its own notebook cell, and call it
  repeatedly with new potentials. Workspaces of the same shape reuse the
  compiled code.
- **Precision.** `import jitr` enables 64-bit floats in JAX for the whole
  process.

## Batches of potentials

A batch of potentials, e.g. one per parameter sample, is solved in one call
with `jax.vmap`: give every field of the `Potential` a leading sample axis
(`jax.tree.map(lambda *x: jnp.stack(x), *potentials)` stacks a list), and
every result gains that axis:

```python
xs = jax.vmap(ws.xs)(potentials)                    # xs.dsdo: (P, NE, Nθ)
xs = jax.vmap(ws.dwba, in_axes=(0, None))(Up, Un)   # Un shared by the batch
```

Each batch size compiles once. Each step of the solver then holds
`batch_size` systems per sample, so for large blocks build the workspace with
a smaller `batch_size`. On a CPU the gain over a loop is modest; on a GPU the
batch fills the device.

## Elastic scattering

| v3 | v4 |
|---|---|
| `Solver(N)` | gone; pass `nbasis` to the workspace |
| `elastic.DifferentialWorkspace.build_from_system(reaction, kin, R, solver, lmax, angles)` | `elastic.Workspace(reaction, kin, R, lmax, nbasis, angles=angles)` |
| `elastic.IntegralWorkspace(...)` | the same `Workspace`, without `angles` |
| `ws.radial_grid()` | `ws.r` |
| `ws.xs(central_potential=U, spin_orbit_potential=Uso, coulomb_potential=Vc)` | `ws.xs(Potential(central=U, spin_orbit=Uso, coulomb=Vc))` |
| `xs.dsdo`, `xs.Ay`, `xs.Q` `(Nθ,)`; `xs.t`, `xs.rxn` scalars | the same fields, `(NE, Nθ)` and `(NE,)`; `xs.Ay`, `xs.Q` are `None` unless the projectile has spin 1/2 |
| `ws.rutherford` `(Nθ,)` | `xs.rutherford`, `(NE, Nθ)` at the result's own angles, or `None` for neutral projectiles; `ws.rutherford(angles)` computes it without a solve |
| `xs.dsdo / ws.rutherford` | `xs.ratio_to_rutherford` |
| `splus, sminus = ws.smatrix(...)` | `S = ws.smatrix(Potential(...))`, `(NE, NB, nch, nch)` over J^π blocks; `ws.to_lj(S)` gives `[energy, l, j]` with `j = l + 1/2, l - 1/2` |
| `ws.transmission_coefficients(...)` | `1 - abs(ws.to_lj(S))**2` |

Blocks are padded to the largest one. For a deuteron (one- and two-channel
blocks) `Workspace(..., block_sizes=2)` solves them apart, about twice as
fast; see `jitr.xs.coupled` for the trade-off with compile time.

`Potential` is `jitr.xs.coupled.Potential`, with fields `central`,
`spin_orbit`, `coulomb`, `nonlocal_central` and `nonlocal_spin_orbit`, each
optional. The projectile spin follows from the reaction: 1/2 for n, p, t and
³He, 1 for d (with tensor analyzing powers), 0 otherwise (no spin-orbit). The
spin-orbit potential multiplies `2 l·s` (`l·σ` for nucleons). To match,
`jitr.folding.jlm.spin_orbit_jlmb` now returns `(1/r) dρ_SO/dr`, which is `−2×`
its v3 value: pass `(lambda_vso(E) + 1j * lambda_wso(E)) * F` as `spin_orbit`
as is. `ws.at_angles(angles)`
gives the same workspace at other angles, sharing the solver.
`ws.xs_from_smatrix(S, angles)` evaluates one S-matrix at any angles. For
experimental data at different angles at each energy,
`ws.xs_per_energy(S, [angles_0, angles_1, ...])` returns one result per
energy. It pads every list to the longest, so it compiles once per longest
length, not once per energy.

### Results

Results are frozen dataclasses registered with JAX, so they pass through
`jax.jit`, `jax.vmap` and `jax.grad` and work with `jax.tree.map`. They are
not tuples: use the fields by name (`xs.dsdo`), not by position or unpacking.
To take energy `i` of every field, use
`jax.tree.map(lambda x: x[i], xs)`.

Every result extends `jitr.xs.amplitudes.XS`, with `dsdo`, `T`, `sigma` and
`f`:
- `ElasticXS` adds `Ay`, `Q`, `t`, `rxn` and `rutherford`.
- `QuasielasticPnXS` adds `Ay` and `Q`, and `rxn_pn` (the same as `sigma`).

The analyzing powers `T`, `(NE, n_kq, Nθ)`, are labeled. `xs.kq` lists the
`(k, q)` of each row, and you can read them three ways:
- `xs.Tkq(k, q)` returns the complex `T_kq`;
- `xs.iT11` is `Re(i T11)`, the vector analyzing power of a deuteron;
- `xs.T20`, `xs.T21`, `xs.T22` are the real tensor analyzing powers.

For spin 1/2, `Ay = sqrt(2) iT11`.

## JLM and JLMB

The parameterization bundles are named by author and year:

| v3 | v4 |
|---|---|
| `parameterization="original"` (or `"jlm"`, `"paper"`) | `"jlm1977"` (`"original"` still accepted) |
| `parameterization="talys"` (or `"revised"`, `"jlmb-talys"`) | `"bauge1998"` (`"jlmb1998"`, `"talys"` still accepted) |
| `ORIGINAL_PARAMETERIZATION`, `TALYS_PARAMETERIZATION` | `JLM1977`, `BAUGE1998` (old names kept) |
| `potential_JLMB(..., coeffs_D=..., D_damping=...)` (also `coeffs_A`, `coeffs_B`, `coeffs_C`, `coeffs_F`, `coeffs_E_F`, `F_damping`) | `parameterization=dataclasses.replace(BAUGE1998, coeffs_D=..., D_damping=...)` |
| `parameterization=None` | `"jlm1977"`, the bundle `None` stood for |
| `W0(..., damping_eps=...)`, `W1(..., damping_eps=...)` | gone (fixed at `DAMPING_EPS`) |

`potential_JLMB`, `isovector_JLMB` and `pn_transition_bauge2001` now default to
`parameterization="bauge1998"`, the refitted imaginary kernels of Bauge,
Delaroche and Girod (1998) that define JLMB. In v3 the default was no bundle,
so the original 1977 imaginary kernels were used; pass
`parameterization="jlm1977"` for those. `potential_JLM` defaults to
`"jlm1977"`.

The coefficient tables and damping constants are fields of the bundle, not
keyword arguments: to change one, pass a modified bundle,
`parameterization=dataclasses.replace(BAUGE1998, D_damping=300.0)`. In v3 a
named bundle silently overrode explicit coefficients.

## Quasi-elastic (p,n)

`jitr.xs.lane_pn` is merged into `jitr.xs.quasielastic_pn`:

| v3 | v4 |
|---|---|
| `quasielastic_pn.Workspace(reaction, ke, kx, solver, angles, lmax, R, tmatrix_abs_tol)` | `quasielastic_pn.Workspace(reaction, ke, kx, R, lmax, nbasis, angles=angles)` |
| `ws.xs(U_p_coulomb, U_p_central, U_p_spin_orbit, U_n_central, U_n_spin_orbit, U1_central, U1_spin_orbit)` | `ws.dwba(Up, Un, U1).dsdo` with `Up = Potential(central, spin_orbit, coulomb)`, `Un = Potential(central, spin_orbit)`, `U1 = Potential(central, spin_orbit)` or `None` |
| `ws.observables(...)` (DWBA), `lane_pn.Workspace(...).observables(...)` (CC) | `ws.dwba(...)`, `ws.cc(...)`: `QuasielasticPnXS` (fields `dsdo`, `Ay`, `Q`, `rxn_pn`, `T`, `f`) |
| `lane_pn` `integrated_xs` | `.rxn_pn` |
| fixed angles | `ws.at_angles(angles)`; without `angles`, integrated cross sections only |
| `ws.tmatrix(...)` → `(Tpn, Sn, Sp)` indexed `[l, j]` | `ws.tmatrix(Up, Un, U1)` → `(T, Sp, Sn)` indexed `[energy, block]` |

Each missing term of `U1` defaults to the isovector difference
`-(U_n - U_p)·sqrt(N-Z)/(N-Z-1)`, built from the neutron potential of the
residual nucleus and the proton potential of the target. Pass zeros to
switch a term off. `isovector_factor` raises in two cases where v3 gave
wrong numbers silently:
- `N <= Z`: (p,n) cannot reach an isobaric analog state;
- `N - Z = 1`: the default is 0/0. Pass `U1` explicitly, e.g.
  `U1 = -(U_n(target) - U_p(target)) / sqrt(N-Z)`, with both potentials on
  the target at a common energy.

## Coupled channels and the solver

| v3 | v4 |
|---|---|
| `ProjectileTargetSystem`, `get_partial_wave_channels`, `Channels`, `Asymptotics`, coupling callables | `jitr.xs.coupled.Workspace(channel_radius_fm, nbasis, levels, lmax, k2, mu, eta)` with `levels = [jitr.reactions.Level(I, parity, s), ...]` and `k2, mu, eta = jitr.utils.kinematics.level_kinematics(kin, Ex)` |
| `solver.solve(channels[l], asymptotics[l], local_potential=V)` | `S = ws.smatrix(local=[(C, v), ...], nonlocal_=[...])` over all J^π blocks and energies (the open mask is `ws.is_open`); `C` is a constant coupling matrix (`np.eye`, `spin_orbit(ws.blocks, levels)`, `rotor(ws.blocks, levels, λ)` for even `λ`, ...) |
| one channel of a coupled system | `ws.channel(c)`: the single-level workspace of channel `c` of every block, its arrays views of the parent's |
| `Wavefunctions(...).uint()` | `S, u, u_a = ws.wavefunctions(local=..., weights=...)`, values on `ws.r` |
| `Wavefunctions(...).uext()`, `uint()` at any `r` | gone: values are on the mesh `ws.r` only; outside the channel radius use `free_solutions.coulomb_hankel_table` with `S` (below) |
| `free_solutions.Gamow_factor` | gone |
| `utils.complex_det`, `utils.block`, `utils.second_derivative_op`, `utils.eval_scaled_interaction`, `utils.eval_scaled_nonlocal_interaction` | gone (numba helpers of the v3 solver) |
| `reactions.make_channel_data`, `SingleChannelData`, `scalar_couplings`, `spin_half_orbit_coupling` | gone; `jitr.reactions.jpi_blocks`, `spin_orbit`, `rotor` |
| `jitr.quadrature.Kernel`, `jitr.rmatrix.Solver` | `jitr.rmatrix`: `mesh(n, a)`, `solve(...)` (one block), `interaction`, `integrate`, `integrate2`, `fourier_bessel`, `fourier_bessel2`, `laguerre` |
| `utils.schrodinger_eqn_ivp_order1`, `utils.smatrix`, `make_channel_data` | `utils.radial_equation(r, y, l, k, mu, potential)` with `scipy.integrate.solve_ivp`, matched with `free_solutions.coulomb_hankel_table` (see `examples/local.py`) |

The interior wavefunctions are the symmetrized, flux-normalized
`ũ_c = u_c/√μ_c`, which outside the potential are
`k_c^{-1/2} (i/2)[w_c H⁻_c − (S w)_c H⁺_c]`.

## Frame transforms

`Reaction.to_lab_frame` and `to_cm_frame` are replaced by `Reaction.boost`,
which takes the entrance kinematics, so the c.m. energy is never confused
with the lab energy (v3's `to_cm_frame` took `Elab` where `Ecm` belongs and
returned slightly wrong angles):

| v3 | v4 |
|---|---|
| `rxn.to_lab_frame(theta_cm, Ecm, Q)` | `rxn.boost(rxn.kinematics(Elab), Q).to_lab(theta_cm)` |
| `rxn.to_cm_frame(theta_lab, Elab, Q)` | `rxn.boost(rxn.kinematics(Elab), Q).to_cm(theta_lab)` |

`Q` defaults to the reaction's own. The boost also gives the solid-angle
Jacobian `jacobian(theta_cm)` and transforms cross sections,
`dsigma_to_cm(xs_lab, theta_lab)` and `dsigma_to_lab(xs_cm, theta_cm)`;
`rxn.boost(kin, relativistic=True)` uses exact two-body kinematics. Energy
grids broadcast: outputs are `(NE, Nθ)`. Invalid entries (closed channels,
angles outside [0, 180], lab -> c.m. where the map is double valued) are NaN;
`boost.check()` raises instead. `jitr.utils.kinematics.cm_to_lab_frame` and
`lab_to_cm_frame` keep their v3 signatures.

## Smaller removals

| v3 | v4 |
|---|---|
| `InelasticReaction`, `TotalReaction`, `AbsorptionReaction` | `Reaction(target, projectile, process="inl" / "tot" / "abs")` |
| `InclusiveReaction`, `GammaCaptureReaction`, processes `"x"`, `"f"`, `"non"`, `"sct"`; `Gamma`, `Electron`, `Positron` | gone: a `Reaction` is between nuclei, and an unknown process raises |
| `Particle`, `Particle.parse` | `Nucleus`, `Nucleus.parse` |
| `get_symbol(A, Z)`, `get_latex(A, Z)` | `symbol(A, Z)`, `symbol(A, Z, latex=True)` (or `str(nucleus)`, `nucleus.latex()`) |
| `these_things_are_all_nuclei` | gone |
| `Reaction.Ef`, `threshold` could be `None` | always floats |
| `Global.get_params(A, Z, Elab)` (KDUQ, CHUQ, WLH) | `calculate_params(projectile, (A, Z), Elab, *model.params.values())` |
| flat parameter files `{"KDHartreeFock_V1_0": ...}` (omplib layout) in `kduq.Global`, `chuq.Global`, `wlh.Global` | nested files only, `{"KDHartreeFock": {"V1_0": ...}}`; convert by splitting each key at its first `_` |
| posterior directories `data/KDUQFederal/{i}/parameters.json` (also `KDUQDemocratic`, `CHUQFederal`, `CHUQDemocratic`, `WLHSamples`) | one records file per posterior, `data/KDUQFederal.json`: a JSON array, entry `i` is sample `i`; `kduq.Global(projectile, record=records[i])`, or `kduq.get_samples(projectile, posterior)` for all of them |
| `free_solutions.H_plus(s, l, eta)`, `H_minus`, `H_plus_prime`, `H_minus_prime` | `coulomb_hankel_table(s, eta, l)`, fields `Hp`, `Hm`, `Hpp`, `Hmp` at index `l` |
| `density.proton_density(A, Z, r)`, `neutron_density`, `matter_density` | `density.density_table(A, Z).proton_density(r)` etc. |
| `density.read_rad_file`, `write_density_npz` | `scripts/convert_density_tables.py` |
| `mass.binding_energy`, `mass.__MASS_MODELS__` | `mass.mass(A, Z)`; `mass.mass_models()` |
| `ILDAFolder.differentiate`, `poly.poly1d_deriv`, iterating a `ChannelKinematics` | gone (`jax.tree.leaves(kinematics)` for the last) |

The mass and density tables are read on first use instead of at
`import jitr`.

## Results that change

- **Nonlocal potentials.** v3 divided nonlocal interactions by the channel
  wavenumber once too often. v4 reproduces the exact Yamaguchi phase shifts
  of Descouvemont, Comput. Phys. Commun. 200 (2016) 199, Example 5.
- **`yamaguchi_swave_delta`** had the sign of the scattering length wrong.
- **`perey_buck_nonlocal`** used `z = 2π r r'/β²` instead of `2 r r'/β²`.
- **JLMB** defaults to the `bauge1998` imaginary kernels (above), and
  `spin_orbit_jlmb` is `−2×` its v3 value, to match the `2 l·s` convention.
- **No early exit.** Every partial wave up to `lmax` is solved, so results can
  differ from v3 at the level of the old tolerances (`1e-6` by default).
