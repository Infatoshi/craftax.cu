"""Generate the pinned CPU rounding tables; no game seeds or trajectories."""

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import tempfile

# The reference is CPU XLA, even on a machine with visible GPUs.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "false"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

EXPECTED = {
    "reference_constants.cuh": "c98bc78e219728e63b38192928fd22a2304d3b73eb62dccf0b755c7797098654",
    "gradient_table.bin": "2cebb5f8d944eaa5edf3f1669c629d979df735b4efa67d41e0cf63d52226dd06",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated")
    args = parser.parse_args()
    for name, version in {"craftax": "1.6.1", "jax": "0.6.2", "jaxlib": "0.6.2"}.items():
        actual = importlib.metadata.version(name)
        if actual != version:
            raise SystemExit(f"Need {name}=={version}; found {actual}")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from craftax.craftax.constants import TORCH_LIGHT_MAP
    from craftax.craftax.craftax_state import EnvParams
    from craftax.craftax.util.game_logic_utils import calculate_light_level

    jax.config.update("jax_threefry_partitionable", True)
    params = EnvParams()
    light = jax.jit(lambda t: calculate_light_level(t, params))
    steps = jnp.arange(100001, dtype=jnp.int32)
    daylight = np.asarray(jax.jit(lambda ts: jax.lax.map(light, ts))(steps))
    initial = np.asarray(jax.jit(lambda: calculate_light_level(0, params))())

    def array(name, values, storage="static const"):
        bits = np.asarray(values, np.float32).reshape(-1).view(np.uint32)
        rows = [",".join(f"0x{int(v):08x}u" for v in bits[i:i + 12])
                for i in range(0, len(bits), 12)]
        return f"{storage} uint32_t {name}[{len(bits)}] = {{\n" + ",\n".join(rows) + "\n};\n"

    header = "#pragma once\n#include <stdint.h>\n"
    header += array("official_daylight_bits", daylight)
    header += array("official_torch_bits", TORCH_LIGHT_MAP, "__device__ __constant__")
    header += f"constexpr uint32_t OFFICIAL_INITIAL_LIGHT_BITS=0x{int(initial.view(np.uint32)):08x}u;\n"

    @jax.jit
    def gradients(words):
        unit = jax.lax.bitcast_convert_type(words | jnp.uint32(0x3f800000), jnp.float32) - 1.
        angle = jnp.float32(2 * jnp.pi) * unit
        return jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)

    args.out.mkdir(parents=True, exist_ok=True)
    # Publish only after BOTH tables match the qualified bytes. A different
    # CPU/compiler/libm must not silently produce a different engine.
    with tempfile.TemporaryDirectory(dir=args.out) as directory:
        temporary = Path(directory)
        (temporary / "reference_constants.cuh").write_text(header)
        chunk = 1 << 18
        with (temporary / "gradient_table.bin").open("wb") as output:
            for lo in range(0, 1 << 23, chunk):
                np.asarray(gradients(jnp.arange(lo, lo + chunk, dtype=jnp.uint32))).tofile(output)
        for name, expected in EXPECTED.items():
            actual = hashlib.sha256((temporary / name).read_bytes()).hexdigest()
            if actual != expected:
                raise SystemExit(f"{name}: reference rounding mismatch ({actual}); "
                                 "qualified generator used Linux x86-64, glibc 2.39")
        for name in EXPECTED:
            (temporary / name).replace(args.out / name)
            print(f"{args.out / name}: {EXPECTED[name]}")


if __name__ == "__main__":
    main()
