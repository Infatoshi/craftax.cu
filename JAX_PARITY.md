# Full-game CUDA: JAX RNG and numerical semantics

This change replaces the full CUDA engine's shortcut RNG with JAX's
partitionable Threefry2x32, including integer sampling, weighted choice and
random-key consumption. It also preserves the pinned reference's float32
state, world-generation rounding, reward/damage contraction, inactive mob
updates and termination semantics.

The comparison target is Infatoshi/craftax.cu commit
`13202363e1f7a4bb0e7b95255b6425c5eab16f07`. The C and classic implementations
are unchanged. Upstream's existing 843-value packed policy interface is
retained; it is separate from JAX's 8,268-value symbolic observation.

## Performance

Matched upstream-versus-branch measurements and reproduction commands are
recorded in `PERFORMANCE.md`. The historical numbers in the main README
refer to the earlier shortcut-RNG implementation.

## Build

Generate constants once in a Python environment containing `craftax==1.6.1`,
`jax==0.6.2` and `jaxlib==0.6.2`. The qualified generator runs on Linux x86-64
with glibc 2.39. It selects CPU explicitly and verifies the resulting bytes
against pinned SHA-256 hashes before publishing either table.

```bash
make jax-constants PYTHON=/path/to/pinned/environment/bin/python
make craftax_full_cuda NVCC=/usr/local/cuda/bin/nvcc
./craftax_full_cuda bench --envs 1024 --iters 1000 --seed 42
```

For a build host without a visible GPU, select an explicit architecture:

```bash
make craftax_full_cuda NVCC=/usr/local/cuda/bin/nvcc \
  NVCCFLAGS_FULL='-O3 -arch=sm_120 --expt-relaxed-constexpr -fmad=false'
```

Use `-fmad=false` and do not enable `--use_fast_math`. Runtime needs CUDA and
`gradient_table.bin` beside the executable; it does not need Python or JAX.
If moving the executable, copy that asset too. Generated files are ignored
by Git. The generator rejects a different compiler/libm rounding result.

The 64 MiB gradient table covers **all 2^23 possible float32 uniform draws**,
independently of world seeds. CPU XLA and CUDA round sine/cosine differently;
the table preserves CPU values. A smaller header holds the bounded episode
clock and other scalar reference constants.

## Reference boundary

The target is the unmodified **Craftax 1.6.1 / JAX and JAXlib 0.6.2 CPU**
public API, default environment parameters, partitionable Threefry2x32 and
float64 disabled. Call the official API's own JIT-compiled `reset` and `step`
directly. Wrapping them in a larger JIT/scan can change floating-point
contraction even in stock JAX; arbitrary JAX versions, devices and JIT
compositions are not covered.

The seed helper begins with:

```python
rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
obs, state = env.reset(reset_key)
```

The native auto-reset stream splits `rng` once per action and splits that
step key again into gameplay/reset keys, matching the official wrapper.
With official auto-reset disabled, pass the gameplay child to `env.step`.
The same integer seed with a different key tree is a different trajectory.
Benchmark action sampling is independent of the game RNG. Changing the RNG
changes generated worlds and outcomes, so old shortcut-RNG traces differ.

Use default curriculum and reward settings for official comparisons.
Default-size worlds and episodes through termination are the supported
scope. Custom fractal angles and episodes beyond the default time limit
are not supported. The revised float32 state layout is not ABI-compatible
with old raw dumps. Materialize lazy floors before exporting full state.

## Correctness checks

The extracted engine passed 140 differential reset/rollout/gameplay and
auto-reset cases plus a longer deterministic trace: **11,245 actions** in
all, comparing every state field, float bit, symbolic observation, reward,
termination result and info value with the pinned official API. The cases
include earlier world-generation counterexamples at seeds 1,002,187 and
2,000,008. These finite checks do not prove equivalence for every seed.

The build also regenerated both constant assets byte-for-byte and matched
1,584 RNG output words against stock JAX: keys, splits, fold-in, uniform
bits/floats and integer draws. Compiling the same differential harness
against the qualified source and the extracted branch produced identical
PTX instructions and data after renaming the compiler's internal module
identifier. All CUDA builds used CUDA 12.8, `sm_120` and `-fmad=false`.
