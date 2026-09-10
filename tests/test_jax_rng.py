# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["jax==0.6.2", "jaxlib==0.6.2", "numpy==2.2.6"]
# ///
"""Run with: uv run tests/test_jax_rng.py

Bit-exact CPU reference checks for RNG and distributions only. This does
not validate CUDA execution, world generation, or whole-engine parity.
The C++ fixture includes the actual production headers.
"""

import ctypes as ct
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "false"
os.environ["JAX_THREEFRY_PARTITIONABLE"] = "true"
os.environ["JAX_DEFAULT_PRNG_IMPL"] = "threefry2x32"

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_threefry_partitionable", True)
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_prng_impl", "threefry2x32")


def main():
    assert jax.__version__ == "0.6.2", jax.__version__
    assert all(device.platform == "cpu" for device in jax.devices())
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    boolean = np.ctypeslib.ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")
    checks = 0

    def equal(actual, expected, case):
        nonlocal checks
        checks += 1
        np.testing.assert_array_equal(actual, np.asarray(expected), err_msg=case)

    with tempfile.TemporaryDirectory(prefix="craftax-rng-") as tmp:
        library = Path(tmp) / "rng.so"
        subprocess.run(
            shlex.split(os.environ.get("CXX", "c++"))
            + ["-std=c++17", "-O2", "-fPIC", "-shared", "-ffp-contract=off",
               str(Path(__file__).with_name("jax_rng_host.cpp")), "-o", str(library)],
            check=True,
        )
        lib = ct.CDLL(str(library))
        signatures = {
            "rng_key": ([ct.c_uint32, u32], None),
            "rng_split": ([u32, u32, ct.c_size_t], None),
            "rng_fold": ([u32, ct.c_uint32, u32], None),
            "rng_uniform": ([u32, f32, ct.c_size_t], None),
            "rng_randint": ([u32, ct.c_int32, ct.c_int32, i32, ct.c_size_t], None),
            "rng_choice": ([u32, f32, ct.c_int], ct.c_int),
            "rng_mask": ([u32, boolean, ct.c_int, ct.c_bool], ct.c_int),
        }
        for name, (args, result) in signatures.items():
            getattr(lib, name).argtypes = args
            getattr(lib, name).restype = result

        seeds = [0, 1, 2, 7, 42, 123, 65535, 65536, 2**31 - 1, 2**31, 2**32 - 1]
        weights = [np.asarray(w, dtype=np.float32) for w in
                   ([1], [0, 1], [1, 0], [0.25, 0.75], [1, 2, 3],
                    [0.1, 0, 0.2, 0.7], list(range(16)), [0, 0], [np.nan, np.nan])]
        cells = np.arange(2304)
        masks = {
            "all": np.ones(2304, dtype=np.bool_),
            "empty": np.zeros(2304, dtype=np.bool_),
            "first": cells == 0,
            "last": cells == 2303,
            "stride7": cells % 7 == 0,
            "irregular": ((cells * 1103515245 + 12345) % 65536) < 19000,
            "block_edges": np.isin(cells, [15, 16, 255, 256, 2303]),
        }
        for seed in seeds:
            key = np.empty(2, dtype=np.uint32)
            lib.rng_key(seed, key)
            ref_key = jax.random.PRNGKey(seed)
            equal(key, ref_key, f"PRNGKey seed={seed}")
            for n in (1, 2, 3, 17, 257):
                out = np.empty((n, 2), dtype=np.uint32)
                lib.rng_split(key, out, n)
                equal(out, jax.random.split(ref_key, n), f"split seed={seed} n={n}")
            # Also test a nontrivial key whose first word is not zero.
            for key_index, ref in enumerate((ref_key, jax.random.split(ref_key, 3)[2])):
                key = np.asarray(ref, dtype=np.uint32).copy()
                context = f"seed={seed} key_variant={key_index} key={key.tolist()}"
                for data in (0, 1, 42, 2**31, 2**32 - 1):
                    out = np.empty(2, dtype=np.uint32)
                    lib.rng_fold(key, data, out)
                    equal(out, jax.random.fold_in(ref, data), f"fold_in {context} data={data}")
                for n in (1, 2, 17, 2304):
                    out = np.empty(n, dtype=np.float32)
                    lib.rng_uniform(key, out, n)
                    expected = np.asarray(jax.random.uniform(ref, (n,), dtype=jnp.float32))
                    equal(out.view(np.uint32), expected.view(np.uint32), f"uniform bits {context} n={n}")
                for lo, hi in ((0, 1), (0, 2), (0, 3), (0, 17), (0, 2304),
                               (-17, 23), (-128, -1), (-1, 1), (7, 7), (7, 3)):
                    out = np.empty(257, dtype=np.int32)
                    lib.rng_randint(key, lo, hi, out, out.size)
                    equal(out, jax.random.randint(ref, out.shape, lo, hi, dtype=jnp.int32),
                          f"randint {context} lo={lo} hi={hi}")
                for index, p in enumerate(weights):
                    actual = lib.rng_choice(key, p, len(p))
                    equal(actual, jax.random.choice(ref, len(p), p=jnp.asarray(p)),
                          f"choice_small {context} weights_case={index} weights={p.tolist()}")
                for name, mask in masks.items():
                    for normalized in (False, True):
                        p = jnp.asarray(mask, dtype=jnp.float32)
                        if normalized:
                            p = p / p.sum()
                        equal(lib.rng_mask(key, mask, len(mask), normalized),
                              jax.random.choice(ref, len(mask), p=p),
                              f"choice_mask {context} mask={name} normalized={normalized}")
        print(f"PASS: {checks} CPU RNG/distribution comparisons against JAX {jax.__version__}; "
              "CUDA and whole-engine parity are not tested.")


if __name__ == "__main__":
    main()
