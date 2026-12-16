=============
Release Notes
=============

Below are the notes from all `jitr` releases. For more details see https://github.com/beykyle/jitr/releases

Release 4.0
-------------

jitr 4 replaces the numba engine with a JAX R-matrix core. The API changes;
see ``docs/migration-v4.md`` for a table mapping the v3 API onto v4.

* The solver is written in JAX: just-in-time compiled, runs on GPUs, and is
  differentiable from the potential through to the observables.
* Systems are solved by J^pi block. Workspaces take a grid of energies and solve
  every block at every energy in one vectorized call.
* ``jitr.xs.coupled.Workspace`` solves general coupled-channels systems of
  levels with any spin, with spin-orbit and rigid-rotor couplings and closed
  channels.
* ``jitr.xs.amplitudes``: cross sections, vector and tensor analyzing powers
  for projectiles of any spin; deuteron elastic scattering in
  ``jitr.xs.elastic``.
* ``jitr.xs.lane_pn`` is merged into ``jitr.xs.quasielastic_pn``, which
  computes both the DWBA and the coupled-channels (p,n) observables.
* ``jitr.rmatrix.Solver``, ``jitr.quadrature``, ``ProjectileTargetSystem`` and
  the channel classes are removed; ``jitr.rmatrix`` holds the mesh and the
  solution of one block.
* The built-in optical potentials evaluate over an energy grid, returning
  ``(NE, N)`` terms for a workspace over the same energies, in one
  evaluation with the energies broadcast against the radial grid. A custom
  ``SingleChannelOpticalModel`` writes ``evaluate`` element-wise in the
  energy (``where``, not ``if``);
  ``elastic.Workspace.at_angles`` reuses a solver for new angles.
* ``block_sizes`` solves groups of J^pi blocks each padded only to its own
  largest block (opt-in; one compiled solve per group). Batches of
  potentials go through ``jax.vmap`` (documented and tested).
* No early exit in partial waves: every wave up to ``lmax`` is solved, and
  ``jitr.utils.suggest_lmax`` picks ``lmax``.
* Results (``ElasticXS``, ``QuasielasticPnXS``) are frozen dataclasses
  registered with JAX, extending ``jitr.xs.amplitudes.XS``. Their analyzing
  powers are labeled: ``kq``, ``Tkq(k, q)``, ``iT11``, ``T20``, ``T21`` and
  ``T22``. ``Ay`` and ``Q`` are ``None`` unless the projectile has spin 1/2.
  The Rutherford cross section is part of the result (``xs.rutherford``,
  ``xs.ratio_to_rutherford``). ``Workspace.rutherford(angles)`` is a method.
* ``elastic.Workspace.xs_from_smatrix`` returns one result. The new
  ``xs_per_energy`` gives different angles at each energy and compiles once.
  ``quasielastic_pn.Workspace`` gains ``at_angles`` and integrated-only
  results.
* ``coupled.Workspace.smatrix`` returns ``S``; the open mask is ``ws.is_open``.
  The channel radius is ``channel_radius_fm``, as in the other workspaces.
  ``rmatrix`` documents how to ``jax.vmap`` a solve; the core modules share
  one notation (``docs/advanced-users.md``).
  ``channel(c)`` returns views of the parent's arrays.
* Lab <-> c.m. transformations go through one object,
  ``jitr.utils.kinematics.Boost`` (``g = v_cm / v*_c`` and ``gamma`` per
  energy, a pytree): ``rxn.boost(kin)`` gives ``to_lab``, ``to_cm``,
  ``jacobian`` (``dOmega_lab / dOmega_cm``, new), ``dsigma_to_cm`` and
  ``dsigma_to_lab``, classical or exactly relativistic, vectorized over
  energies. ``Reaction.to_lab_frame`` and ``to_cm_frame`` are removed:
  v3's ``to_cm_frame`` took the lab energy where the c.m. energy belongs.
  ``cm_to_lab_frame`` and ``lab_to_cm_frame`` keep their v3 signatures.
* Removed: the reaction classes other than ``Reaction`` and
  ``ElasticReaction``, ``Particle`` (merged into ``Nucleus``) and the
  non-nuclear particles, and helpers nothing used (``get_params``,
  ``H_plus`` and friends, the module-level density functions,
  ``binding_energy``); see the migration guide. ``get_symbol`` and
  ``get_latex`` are one ``symbol(A, Z, latex=False)``. The mass and density
  tables load on first use.
* KDUQ, CHUQ and WLH read only the nested parameter-file layout
  (``{"KDHartreeFock": {"V1_0": ...}}``). The flat layout of the deprecated
  omplib project (``{"KDHartreeFock_V1_0": ...}``) now raises. Each
  posterior ships as one records file, ``data/KDUQFederal.json``,
  ``KDUQDemocratic``, ``CHUQFederal``, ``CHUQDemocratic`` and ``WLHSamples``:
  a JSON array with one nested record per sample (``modelErrors`` included),
  replacing a directory of per-sample files. ``Global(..., record=...)``
  reads one record. The samples are unchanged.
* New ``jitr.utils.angular_momentum`` holds 3j/6j symbols and
  Clebsch-Gordan coefficients for half-integer spins.
* Calls that used to give silently wrong answers now raise or are fixed:

  * ``rotor`` raises for odd multipoles, whose phase convention is not
    implemented.
  * ``isovector_factor`` raises for N <= Z, where there is no (p,n) isobaric
    analog state, and for N - Z = 1, where the default ``U1`` is 0/0. Its
    error message says how to build ``U1`` instead.
  * The JLM/JLMB functions take their coefficients only from
    ``parameterization`` (a name or a ``JLMParameterization``; modify one with
    ``dataclasses.replace``). The ``coeffs_*`` and damping keywords, which a
    named bundle silently overrode, are gone.
  * The energy-grid evaluation of the optical potentials is now correct
    for multi-dimensional radial grids and jax kinematics.
  * ``spin_orbit`` is zero on padded channel slots.

* Physics changes that move numbers relative to v3:

  * JLMB defaults to the ``bauge1998`` imaginary kernels.
  * ``spin_orbit_jlmb`` returns ``-2x`` its v3 value, to match jitr's
    ``2 l.s`` spin-orbit convention.
  * ``perey_buck_nonlocal`` no longer has a spurious ``pi`` in its Bessel
    argument.
  * Nonlocal interactions were divided by the channel wavenumber once too
    often.
  * ``yamaguchi_swave_delta`` had the wrong sign of the scattering length.

* ``import jitr`` enables 64-bit floats in JAX for the whole process
  (``jax_enable_x64``).
* Regression tests against the benchmarks of Descouvemont, Comput. Phys.
  Commun. 200 (2016) 199, and against Frescox and TALYS:

  * elastic p, n and d (with tensor analyzing powers), and (p,n) to the
    isobaric analog state;
  * JLM/JLMB elastic dsdo and Ay against TALYS/ECIS, with the remaining
    differences traced to TALYS's folding grid and Coulomb potential.

  Each tolerance is about twice the observed error, and the reason for any
  looser one is recorded with the case.
* numba is no longer a dependency.
* ``jitr.utils.mass``: the uncertainties of ``neutron_fermi_energy`` and
  ``proton_fermi_energy`` counted the error of M(A, Z) twice, although it
  cancels; they now use only the two outer masses. New
  ``mass_difference_uncertainty`` and a ``correlation`` option
  (``"independent"``, the default, or ``"cumulative"``: random-walk errors,
  ``Var = |u_a^2 - u_b^2|``) on the separation and Fermi energies.
* The data files moved from ``src/data`` into the package
  (``src/jitr/data``; ``jitr.data_dir`` points there). Wheels used to
  install them as a top-level ``data`` directory in ``site-packages``.

Release 1.3
-------------
:Date: Aug 1, 2024

* BAND framework compatibility

Release 1.2
-------------
:Date: Jul 29, 2024

* Fix bug in coupled channels, refactor for independence of solver components and physical system Latest


Release 1.1
-------------
:Date: Mar 27, 2024

* update kernel for modularity and ease of use in parametric simulations

Release 1.0
-------------
:Date: Oct 29, 2023

This is the initial functioning release of the framework, which includes support for

  * non-local potentials
  * coupled-channels systems
  * just-in-time compilation


Release 0.3
-------------
:Date: Oct 24, 2023

* major refactors including use of numba.njit for core solver


Release 0.2
-------------

:Date: Aug 14, 2023

* add formatter by @beykyle in https://github.com/beykyle/lagrange_rmatrix/pull/6
* add dynamic versioning by @beykyle in https://github.com/beykyle/lagrange_rmatrix/pull/7


**Full Changelog**: https://github.com/beykyle/lagrange_rmatrix/compare/v0.1.5...v0.2

Release 0.1.5
-------------

:Date: Aug 9, 2023

* tests automated by github actions and `pytest`
* automatic PyPI distribution on release


Release 0.1.4 
-------------

:Date: Aug 9, 2023

* Update pypi-publish.yml by @beykyle in https://github.com/beykyle/lagrange_rmatrix/pull/5


**Full Changelog**: https://github.com/beykyle/lagrange_rmatrix/compare/v0.1.3...v0.1.4

Release 0.1.0
-------------

:Date: Aug 9, 2023

* Initial implementation and organization of project into python package
