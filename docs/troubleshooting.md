# Troubleshooting

## Segmentation faults in XLA on clusters

Symptom: a process (a test run or a batch job) dies with a segmentation
fault while JAX compiles or runs batched complex linear algebra, e.g. the
R-matrix solves in `jitr`, on a cluster node whose stack limit is unlimited
(`ulimit -s` prints `unlimited`).

Cause: on CPU, jaxlib calls LAPACK through SciPy's OpenBLAS
(`scipy.linalg.cython_lapack`) from XLA's worker threads, and a
multithreaded OpenBLAS crashes there when the stack limit is unlimited.
`jitr` code is not involved: the reproducer below uses only JAX and NumPy.

Fix: run OpenBLAS single-threaded, or set a finite stack limit, before Python
starts:

```bash
export OPENBLAS_NUM_THREADS=1
# or
ulimit -s 1048576  # 1 GiB, the value tested
```

What was verified (jaxlib 0.11.2, SciPy 1.17 and 1.18, 16 CPUs, unlimited
stack): the reproducer below segfaults within its first 20 iterations and runs
to `done` with either fix; a test suite of an application built on `jitr`
segfaults the same way and passes with either fix. Restricting XLA to one
thread (`XLA_FLAGS="--xla_cpu_multi_thread_eigen=false
intra_op_parallelism_threads=1"`) did not stop that test-suite crash.

Minimal reproducer:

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
