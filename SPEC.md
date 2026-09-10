# Optional JAX-compatible full CUDA engine

`--jax` selects the full implementation contributed in PR #3, commit
`b9abcf07cedc458d13275b5790856e2d818783fc`. Without it, the engine retains the
RNG, float state layout, and gameplay behavior of `13202363`. This includes
preserving existing behavior where the PR also makes gameplay corrections;
those fixes should be reviewed separately for the default implementation.

The parser accepts `--jax` after the command for every full CUDA mode:
`hash`, `statehash`, `cmp`, `stats`, `bench`, `run`, `runhash`, `runverify`,
`train`, `play`, and `gradcheck`. There is no separate configuration-file
interface in this CLI.

## Build and selection

```bash
make full                         # original engine, no Python/JAX required
make full-jax                     # original plus optional JAX companion
make full-compact-jax             # compact observations, both implementations
./craftax_full_cuda bench --envs 65536 --iters 2048 --jax
./craftax_full_cuda run --envs 8192 --iters 100 --jax
./craftax_full_cuda train --envs 8192 --horizon 128 --iters 200 --save weights.bin --jax
./craftax_full_cuda play --load weights.bin --steps 1000 --record-env 0 --frames frames.bin --jax
```

The optional build uses `uv` with Craftax 1.6.1, JAX 0.6.2, and jaxlib 0.6.2
to generate constants on CPU. Override `JAX_PYTHON` to use an existing pinned
Python environment. Both generated assets must match the contributor's
SHA-256 hashes; incompatible generation fails instead of silently changing
numerical semantics. Build flags must retain `-fmad=false` and exclude
`--use_fast_math`. For explicit GPU targeting, for example an RTX 3090:

```bash
make full-jax NVCCFLAGS_FULL='-O3 -arch=sm_86 --expt-relaxed-constexpr -fmad=false'
```

The same source is compiled separately with `CRAFTAX_JAX` for the optional
engine. The default CLI executes the companion beside its own executable:
`craftax_full_cuda_jax`, or `craftax_full_cuda_compact_jax` for compact builds.
Selection happens before GPU initialization. Missing companions fail with
the required build command. Default builds never load the JAX assets or
allocate its larger state. Keep `gradient_table.bin` beside the companion
when moving binaries. Direct companion invocation always uses JAX semantics.
Library consumers may compile with `CRAFTAX_CU_LIB` and `CRAFTAX_JAX`.

## Reference boundary

This targets the directly called public CPU API of Craftax 1.6.1 and JAX/jaxlib
0.6.2, partitionable Threefry2x32, float64 disabled, and default environment
parameters. It does not promise equivalence with JAX GPU execution, other
versions, custom fractal angles, or arbitrary enclosing JIT/scan compositions.
The native seed/key stream starts with:

```python
rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
obs, state = env.reset(reset_key)
```

The auto-reset stream splits `rng` per action and the resulting step key into
gameplay/reset keys. The same integer seed with a different key tree is not
the same trajectory. Default reward/curriculum settings are required for
reference comparisons. Materialize lazy floors before comparing full state.
The packed 843-value policy observation remains distinct from JAX's symbolic
observation. Compact mode retains its existing observation format.

## Artifact identity

Startup prints the engine identity. New weight files use a CFW2 header with
engine mode and reference identity embedded before the weights. Loading
weights from another mode or reference fails. Legacy CFW1 weights remain
readable only in default mode. These files contain model weights, not a full
optimizer/environment snapshot, and training has no checkpoint-resume CLI.
Older external readers that only understand CFW1 need updating for new files.
Replay frame/level files retain their byte layout and receive a `.meta.json`
sidecar with engine identity and seed. These additions do not make old C
trajectory dumps compatible with `cmp --jax`.

## Evidence and tests

The contributor's raw 60-trial sweep is retained in `benchmarks/jax_rng.json`.
At 65,536 environments in split mode, the reported median stepping rates are
83.41M default versus 66.13M JAX steps/s, with sampled memory 12,666 versus
16,618 MiB. Those are the contributor's measurements on a Blackwell Max-Q,
not measurements of this integration. The GPU was not exclusively reserved.
They exclude policy inference/training and do not predict training slowdown.

### Verified RTX 3090 results, 2026-09-10

`benchmarks/jax_rng_3090.json` contains all 60 trials of this integration,
including stdout/stderr, binary/source hashes, CPU affinity, GPU clocks,
power and sampled memory. The run held an exclusive machine lease; no foreign
GPU compute process was observed before or during any trial. Hardware was the
24 GiB RTX 3090 on anvil, driver 610.43.02, CUDA 13.3.73, 420 W power limit,
`sm_86`, `-O3`, `--expt-relaxed-constexpr`, `-fmad=false`. Clocks were not pinned.
Both modes used logical CPUs 0–7, the same five seeds and alternating AB/BA
order, 2,048 timed steps and the existing ten warm-up steps. Observations were
packed843, with default rewards, no curriculum, and lazy floors.

| Mode | Environments | Default M steps/s | JAX M steps/s | Paired throughput loss | Paired JAX/default range |
|---|---:|---:|---:|---:|---:|
| split | 256 | 2.07 | 1.53 | 26.2% | 73.7–79.2% |
| split | 8,192 | 24.45 | 19.03 | 22.4% | 77.1–78.3% |
| split | 65,536 | 41.51 | 31.75 | 23.5% | 76.2–76.9% |
| mega | 256 | 1.36 | 1.09 | 20.0% | 79.7–80.1% |
| mega | 8,192 | 23.52 | 18.79 | 20.1% | 79.7–79.9% |
| mega | 65,536 | 35.10 | 25.84 | 26.4% | 73.5–73.7% |

At 65,536 environments in split mode, sampled median process GPU memory was
9,986 MiB default versus 13,938 MiB JAX, an increase of 3,952 MiB. Zero memory
entries in short trials indicate missed samples, not zero allocation. The
first small-batch default trial was slower than the later four; all trials
are retained and the table exposes the paired range. These environment-only
measurements do not establish the training slowdown or isolate RNG cost.

Reproduce after acquiring a machine lease, using the actual GPU UUID from
`nvidia-smi --query-gpu=uuid --format=csv,noheader`:

```bash
CUDA_VISIBLE_DEVICES=GPU-ecbcfcc5-aaeb-e4c5-b343-a86d7e9a6e64 \
  uv run --no-project python benchmarks/sweep_jax.py \
  --output benchmarks/jax_rng_3090.json --lease-agent YOUR_LEASE_AGENT \
  --build-flags='-O3 -arch=sm_86 --expt-relaxed-constexpr -fmad=false -w'
```

The script verifies the live exclusive lease and GPU UUID, aborts on observed
foreign GPU compute, and retains partial results on failure. It never changes
GPU clocks or the power limit.

```bash
uv run --no-project python tests/test_full_mode.py
uv run tests/test_jax_rng.py
uv run --no-project python tests/test_full_cli.py --binary ./craftax_full_cuda --host-only
make jax_engine_trace
# The following commands require an idle GPU and the machine's GPU lease.
uv run --no-project python tests/test_full_cli.py --binary ./craftax_full_cuda
uv run tests/test_jax_engine.py --binary ./jax_engine_trace --steps 32
```

The CPU tests exercise mode dispatch, missing companions, checkpoint format
compatibility, replay metadata, and production RNG/distribution headers
against stock JAX. The contributor reported 140 whole-engine comparison
cases and 11,245 actions but did not include that harness in PR #3; the CPU
RNG tests do not reproduce or replace it.

The additional CUDA/public-JAX smoke test compares reset and sampled-action
rollouts for seeds 0, 42, 1002187, and 2000008. It checks selected player
fields, state RNG, all nine map/item/light arrays, rewards, and termination
with exact float bits. It uses eager floors; it does not cover observations,
inventory, mobs, info, all state fields, or the default lazy floor path.
The real-CLI test separately covers default lazy execution, split/mega
trajectory agreement, policy rollout, training, checkpoint loading and
replay metadata in both modes. An optional baseline executable checks that
default trajectories remain unchanged.

On this 3090, both CLI variants passed all 16 GPU checks each, including
training, finite saved weights, replay metadata, and rejecting cross-mode
checkpoints. The public-JAX smoke test passed all four 32-action traces and an
additional seed-42 trace of 1,024 actions with five terminations/automatic
resets, comparing the stated fields and all floor maps exactly. This does not
replace the contributor's missing full-state/observation differential suite.

>>> NEXT: Obtain the contributor's full differential harness and reproduce
its coverage, then measure policy rollouts and training with an exclusive
GPU lease before reconsidering the default engine.
