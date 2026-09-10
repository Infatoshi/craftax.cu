# Development log

## 2026-09-10: Optional `--jax` integration

Work lives at `/home/infatoshi/kernels/craftax.cu` on the current `anvil` host,
branch `feature/jax-cli`. Live hardware reports one RTX 3090; the installed
`/usr/local/cuda-13.2/bin/nvcc` reports CUDA 13.3.73. Use live hardware/tool
identity rather than the historical Blackwell machine descriptions.

Integrated PR #3 (`b9abcf07`) behind compile-time `CRAFTAX_JAX`, selected at
runtime by `--jax` through an optional companion. The default implementation
remains `13202363`. Verified that selecting either source alternative
reconstructs its original engine and rollout source exactly through the
checkpoint section, apart from redirecting two documentation references to
SPEC.md. No numerical or gameplay changes were added to either engine during
integration.

Generated reference constants and the 64 MiB gradient table match both pinned
SHA-256 values on glibc 2.43. CPU tests passed 990 JAX RNG/distribution cases
and 18 mode/checkpoint/replay metadata checks. The RNG test was implemented
in an isolated Codex worktree, inspected, copied, and rerun here.

All four CUDA executables and `jax_engine_trace` compiled with CUDA 13.3.73,
`sm_86`, `-O3`, `--expt-relaxed-constexpr`, and `-fmad=false`. Both packed and
compact real CLIs passed their three host-only help/dispatch checks. The real
CLI correctly reports a missing companion from a directory containing only
the default executable. The default source preprocesses without any JAX files
present. `git diff --check` passed.

Built executable SHA-256 values:

- `craftax_full_cuda`: `53ead4a413adefa05eea5151b8ef5fddf6737386246caabcf1cd7f6923b09c57`
- `craftax_full_cuda_jax`: `6cf6ff91171ed55f3c84bed8e43168abc5619b1e6ddab3c352806bbd8d50ee75`
- `craftax_full_cuda_compact`: `e2b706c8308f7d8d3fa9005533dd48a815ad80163eeba522c972823db0d89945`
- `craftax_full_cuda_compact_jax`: `46e4ab51659f8dca6342702ff5c5068cc19e0f24819928454d21a59a8f3d0e66`
- `jax_engine_trace`: `eb53dd62746c6a50899089c5a69675a6cba2cba9350c9364fceae05e16e0feac`

GPU execution remains blocked. Multiple machine-lease acquisition attempts
were refused because another GPU sweep held and renewed the machine lease. The last observation at approximately 14:11 MDT showed expiry extended
to 14:20:28 MDT; brief idle GPU readings do not release that lease. A read-only
SSH probe to `gamer` also failed with exit 255. No GPU work was launched or
other job interrupted. The temporary lease request was released as failed.

The additional bounded public-JAX smoke harness is included as source in
`tests/`, but its CUDA comparison has not run. Its CPU API/schema validation
passed in the isolated worktree. Actual CLI trajectory, training, and replay
tests also await the GPU lease. Run the commands in SPEC.md after acquiring
it; do not treat host dispatch or RNG comparisons as GPU/whole-engine parity.
The contributor's original 140-case harness is still absent. No performance
comparison has been run for this integration. The integration was prepared on `feature/jax-cli`.

## 2026-09-10 14:39 MDT: RTX 3090 execution and matched sweep complete

The earlier GPU blocker is resolved. Waited for the existing six-hour sweep
to reach its own budget limit; no other job was killed or interrupted.
Acquired the exclusive machine lease as `craftax-jax-3090` at 14:35 MDT and
released it as done after validation and measurement.

Rebuilt all four executables and the JAX trace fixture for `sm_86`. Actual GPU
CLI checks passed 16/16 for packed observations and 16/16 for compact, covering
split/mega hash equality within each mode, direct companion/`--jax` equality,
policy rollout, training, finite saved weights, replay, metadata, and rejection
of checkpoints from the other mode. Seed 42, 32 environments, 128 actions:

- Packed default trajectory: `0x5b69973f83793061`; JAX: `0x1ca1ab20f553162e`.
- Compact default trajectory: `0xb0e636fcf578b391`; JAX: `0x9e1f6c1200b5e5c2`.

The public-JAX comparison passed seeds 0, 42, 1002187, and 2000008 for reset
plus 32 actions each. The additional seed-42 trace passed 1,024 actions and
five automatic resets. All selected scalar fields, state RNG, rewards/dones,
and all nine map/item/light arrays matched exact bits. This uses eager floors
and is not a full-state, observation, or all-gameplay parity proof.

Added `benchmarks/sweep_jax.py` through an isolated Codex worktree, inspected
its lease/process checks and source capture, and reran its parser checks here.
The completed 60-trial sweep is `benchmarks/jax_rng_3090.json`, SHA-256
`8a130e7a1448401c38c4afe9ada9e8de7efc296d136d98002c80c300cdc82c86`.
Independently recomputed all six summaries from their raw trials. The run
reports `comparison_valid=true`; every trial completed and no foreign GPU
compute process was observed. It ran 14:37:05–14:39:27 MDT on the 24 GiB RTX
3090, driver 610.43.02, CUDA 13.3.73, 420 W limit, CPU affinity 0–7, and matched
compiler flags. Clocks were sampled, not pinned. Five paired seeds, alternating
order, 2,048 steps, ten warm-up steps, packed observations, and default
lazy/reward/curriculum settings match the PR's benchmark method.

At 65,536 environments in split mode: median default 41,514,204 steps/s versus
JAX 31,750,127; median paired retention 76.5468%, or 23.4532% lower throughput.
Paired retention ranged 76.1838–76.9320%. Sampled process memory was 9,986 MiB
default versus 13,938 MiB JAX. The PR reported a 20.7% loss on Blackwell Max-Q;
the 3090 has a similar but somewhat larger relative cost and different absolute
throughput. No training throughput claim follows from this environment sweep.

Measured packed executable SHA-256 values supersede the earlier build hashes:
default `31e8f0c047bed2e25a65f15cc409d4baff8fa5d942ddfc0714be23f432d5f68c`,
JAX `54ac3112b9e56de0f6af24f776b35685b2220cc639710f9ac3f9702841284e22`.
All benchmark source and asset hashes are embedded in the JSON. The isolated
worktree was removed. The completed integration is ready for publication.
