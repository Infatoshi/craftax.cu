# Grid of Craftax implementations: {classic, full} x {C, CUDA}.
#   make classic  -> ./craftax_classic  (unified CUDA+CPU binary; CPU-only without nvcc)
#   make full     -> ./craftax_full     (CPU; CUDA port pending)
#   make          -> everything buildable with the toolchains present
.DEFAULT_GOAL := all
CC        := gcc
NVCC      := $(shell command -v nvcc 2>/dev/null)
NVCCFLAGS ?= -O3 -arch=native --expt-relaxed-constexpr --use_fast_math
CPUFLAGS  ?= -O3 -march=native -mtune=native -ffast-math -fno-math-errno \
             -funroll-loops -fopenmp
PYTHON    ?= python3

# Exact full-game CUDA constants. See JAX_PARITY.md for the pinned generator
# environment. Python/JAX is used at build time only.
JAX_HEADERS := $(wildcard jax/*.cuh) jax/generated/reference_constants.cuh
jax-constants: jax/generated/reference_constants.cuh jax/generated/gradient_table.bin
jax/generated/reference_constants.cuh jax/generated/gradient_table.bin &: jax/generate_constants.py
	$(PYTHON) jax/generate_constants.py
gradient_table.bin: jax/generated/gradient_table.bin
	cp $< $@

all: classic full
classic: craftax_classic
full: craftax_full

ifneq ($(NVCC),)
craftax_classic: main_classic.cu craftax_classic.cu craftax_classic_cpu.o
	$(NVCC) $(NVCCFLAGS) main_classic.cu craftax_classic_cpu.o -o $@ -Xcompiler -fopenmp -lpthread -lcublas

craftax_classic_cpu.o: craftax_classic.c
	$(CC) $(CPUFLAGS) -c craftax_classic.c -o $@

# Full-game CUDA port (M2: split step/reset/encode kernels, lazy floors,
# warp-cooperative worldgen, coalesced obs encode). -fmad=false is required:
# the full CUDA engine targets pinned CPU JAX rounding, including explicit
# fmaf operations where the reference fuses. It no longer matches the C RNG.
NVCCFLAGS_FULL ?= -O3 -arch=native --expt-relaxed-constexpr -fmad=false
full: craftax_full_cuda
craftax_full_cuda: craftax_full.cu $(JAX_HEADERS) gradient_table.bin
	$(NVCC) $(NVCCFLAGS_FULL) craftax_full.cu -o $@ -lcublas

# Compact byte observations (996B vs 3372B per env): same gameplay, separate
# observation encoding. Historical C/CUDA trajectory hashes no longer apply.
full-compact: craftax_full_cuda_compact
craftax_full_cuda_compact: craftax_full.cu $(JAX_HEADERS) gradient_table.bin
	$(NVCC) $(NVCCFLAGS_FULL) -DCRAFTAX_COMPACT_OBS craftax_full.cu -o $@ -lcublas
else
craftax_classic: craftax_classic.c
	$(CC) $(CPUFLAGS) -DCRAFTAX_STANDALONE craftax_classic.c -o $@ -lpthread -lm
endif

craftax_full: craftax_full.c
	$(CC) $(CPUFLAGS) craftax_full.c -o $@ -lpthread -lm

clean:
	rm -f craftax_classic craftax_full craftax_full_cuda craftax_classic_cpu.o \
	      craftax_full_cuda_compact

.PHONY: all classic full full-compact clean jax-constants
