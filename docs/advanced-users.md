# Advanced users and developers

## Development environment

This repository uses [`uv`](https://docs.astral.sh/uv/) for Python packaging,
dependency management, virtual environments, and locking.

Clone the repository and install the full development environment:

```bash
git clone https://github.com/beykyle/jitr.git
cd jitr
uv sync --all-groups
```

This creates a local `.venv/` environment and installs the package in
editable mode together with the test, lint, docs, and example dependencies
defined in `pyproject.toml`.

You can run commands through `uv`:

```bash
uv run python
uv run pytest
```

Or activate the environment manually:

```bash
source .venv/bin/activate
```

### Linting and type checking

```bash
uv run ruff check .
uv run black --check .
uv run flake8 src tests
uv run mypy src
```

Test commands are documented on the [Tests](tests.md) page.

## Building the docs

The documentation site is built with Sphinx and MyST-NB. From the
repository root, run:

```bash
uv run --group docs sphinx-build -W -b html docs docs/_build/html
```

The notebooks rendered on the site are copies of the ones in
`examples/notebooks/`, kept under `docs/examples/notebooks/`.

## Notation in the code

The core modules (`rmatrix`, `xs.coupled`, `xs.amplitudes`, `xs.elastic`,
`xs.quasielastic_pn`, `reactions.system`) use one name for each concept.

| Concept | Name |
|---|---|
| level (target state and partition) | `alpha`, `alpha_p` for a second one |
| channel within a J^pi block | `c`, `cp` for a second one (c') |
| J^pi block | `block`; the `Blocks` arrays are indexed `[block, c]` |
| energy index | `energy` |
| mesh points | `n`, `m` |
| list of levels, one level | `levels`, `level` |
| channel radius | `a` inside the math (`rmatrix`, `asymptotics`); `channel_radius_fm` in constructors |
| open-channel mask | `is_open` (also `coupled.Workspace.is_open`) |
| entrance and exit quantum numbers | `l, j, s, I, m, M` and `lp, jp, sp, Ip, mp, Mp` |
| channel pairs of a transition | `pair_block, pair_exit, pair_entrance` |
| shapes | `NE` energies, `NB` blocks, `nch` channels per block, `N` mesh points, `Ntheta` angles |
| kinematics | `kinematics`, `kinematics_entrance`, `kinematics_exit` |

Capitals are the matrices of the papers the code cites: `A`, `R`, `S`, `Z`,
`M`, `H`, `K`, `F` and `C` (a coupling). Broadcasting and gathers go on their
own named lines before the expression that uses them, and each non-obvious
expression has a comment naming the equation it implements.

## Contributing

Contributions are welcome. If you have improvements, bug fixes, or new
examples, feel free to open a pull request. The
[issue tracker](https://github.com/beykyle/jitr/issues) is also a good
place to propose documentation and tutorial improvements.
