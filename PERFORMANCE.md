# Full CUDA performance versus upstream

At 65,536 environments, the default split-kernel path measured **66.13 million
environment steps/s**, versus **83.41 million** for upstream: **79.3% of
upstream throughput** (20.7% lower SPS; approximately 26.1% more time per step).
This includes exact Threefry and the accompanying numerical/state corrections.

Both revisions use the same CUDA compiler, flags, benchmark loop, action
policy and observation format. This compares the complete implementations;
changing RNG changes worlds and outcomes, so it is not an isolated RNG
instruction-cost measurement. No policy-network inference is timed.

## Throughput

Medians of five trials per implementation and configuration. Ratios are the
median of the five paired new/upstream ratios; ranges show those pairs.

| Mode | Environments | Upstream, M steps/s | New, M steps/s | New/upstream | Paired range |
|---|---:|---:|---:|---:|---:|
| split | 256 | 2.16 | 1.66 | 76.6% | 76.3–77.4% |
| split | 8,192 | 43.33 | 34.39 | 78.7% | 78.2–80.3% |
| split | 65,536 | 83.41 | 66.13 | 79.3% | 78.9–80.1% |
| mega | 256 | 1.27 | 1.06 | 83.4% | 82.9–83.9% |
| mega | 8,192 | 38.98 | 31.77 | 81.5% | 81.2–81.7% |
| mega | 65,536 | 79.15 | 57.74 | 72.9% | 72.8–73.0% |

The split path was faster than the megakernel at these batch sizes for both
implementations. `CRAFTAX_CU_MEGA=0` is the default. These numbers do not
characterize unmeasured batch sizes, compact observations or training speed.

## Initialization and memory

Initialization includes CUDA startup, allocation and initial world generation.
It is excluded from the stepping rates above. Fresh-process startup varies
more than stepping; the table reports its median and full observed range.

| Mode | Environments | Upstream init, s (range) | New init, s (range) |
|---|---:|---:|---:|
| split | 256 | 0.358 (0.280–0.686) | 0.422 (0.321–0.675) |
| split | 8,192 | 0.464 (0.292–0.684) | 0.420 (0.339–0.967) |
| split | 65,536 | 0.829 (0.494–0.888) | 0.700 (0.575–1.027) |
| mega | 256 | 0.365 (0.267–0.565) | 0.357 (0.304–0.501) |
| mega | 8,192 | 0.453 (0.278–0.679) | 0.388 (0.299–0.601) |
| mega | 65,536 | 0.473 (0.410–0.655) | 0.775 (0.654–1.561) |

At 65,536 environments, median sampled process GPU memory was **12,666 MiB
upstream versus 16,618 MiB new** for split, and **12,746 versus 16,698 MiB**
for mega. The principal increase is 60.75 KiB/environment for float32 state
plus a shared 64 MiB reference gradient table. Memory was sampled every 0.5 s;
it is an observed process allocation, not an exact allocator high-water mark.
Short small-batch runs sometimes ended between samples; zero entries in the
raw data mean the allocation was not sampled, not that it used no memory.

## Measurement conditions

- GPU: NVIDIA RTX PRO 6000 Blackwell **Max-Q**, 96 GiB, 300 W power limit.
- CUDA 12.8.93; NVIDIA driver 580.159.03; Linux x86-64.
- Flags: `-O3 -arch=sm_120 --expt-relaxed-constexpr -fmad=false`.
- Upstream: `Infatoshi/craftax.cu@13202363e1f7a4bb0e7b95255b6425c5eab16f07`.
- 2,048 timed steps per environment after the CLI’s ten warm-up steps.
- Seeds: 42, 7, 200506, 1337, 420. Each pair uses the same integer seed.
- Five pairs per configuration, alternating upstream/new and new/upstream.
- Same eight logical CPUs (80–87), GPU, lazy floors, default rewards and resets.
- The benchmark emits upstream’s 843-float packed observation each step.
- GPU1 was not reserved exclusively. No competing GPU1 compute process was
  observed at trial boundaries or during sampling; other GPUs were active.

All 60 trials are included. [Raw measurements](benchmarks/jax_rng.json) retain
per-trial rates, startup times, sampled memory and source identity. The earlier
performance figures in the repository README used a different implementation
and benchmark conditions; they are not the baseline for this comparison.

## Reproduce

Build the upstream commit and this branch separately with the flags above
and `-lcublas`. Generate this branch’s constants as described in
[JAX_PARITY.md](JAX_PARITY.md). Run the following command for each binary:

```bash
CUDA_VISIBLE_DEVICES=1 CRAFTAX_CU_LAZY=1 CRAFTAX_CU_MEGA=0 \
CRAFTAX_CU_CURR_P=0 CRAFTAX_CU_DESCEND_BONUS=1 \
  ./craftax_full_cuda bench --envs 65536 --iters 2048 --seed 42
```

Repeat for 256, 8,192 and 65,536 environments, both `CRAFTAX_CU_MEGA=0` and
`1`, and all five seeds. Alternate binary order within successive pairs.
The printed `SPS` excludes initialization. Keep the same CPU affinity and
GPU conditions for both binaries, and record competing processes and clocks.
