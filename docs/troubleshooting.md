# Troubleshooting

## Segmentation faults in XLA on clusters

Symptom: a process (often a test run or a batch job) dies with a segmentation
fault while JAX compiles or runs batched complex linear algebra, e.g. the
R-matrix solves in `jitr`. It happens on cluster nodes whose stack limit is
unlimited (`ulimit -s` prints `unlimited`) and is intermittent.

Cause: on CPU, jaxlib calls LAPACK through SciPy's OpenBLAS from XLA's worker
threads. A multithreaded OpenBLAS running on those threads crashes when the
stack limit is unlimited. `jitr` code is not involved; the reproducer below
uses only JAX and NumPy.

Fix: run OpenBLAS single-threaded, or set a finite stack limit, before Python
starts:

```bash
export OPENBLAS_NUM_THREADS=1
# or
ulimit -s 1048576  # 1 GiB, the value tested
```

Setting `XLA_FLAGS` to limit XLA's own threads does not help.

Minimal reproducer (on an affected node with an unlimited stack it segfaults;
with either fix it runs to `done`):

```python
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

rng = np.random.default_rng(0)
solve = jax.jit(jax.vmap(jnp.linalg.solve))
for it in range(200):
    # new shapes each iteration, so XLA compiles as well as runs
    nb, n = int(rng.integers(8, 64)), int(rng.integers(40, 260))
    A = rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
    A += 10 * np.eye(n)
    B = rng.standard_normal((nb, n, 4)) + 0j
    X = solve(A, B).block_until_ready()
    if it % 20 == 0:
        print(it, nb, n, float(jnp.max(jnp.abs(A @ X - B))), flush=True)
print("done")
```
