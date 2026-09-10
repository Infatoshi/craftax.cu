# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["craftax==1.6.1", "jax==0.6.2", "jaxlib==0.6.2", "numpy==2.2.6"]
# ///
"""Bounded CUDA/public-JAX reset and rollout comparison.

Run: uv run tests/test_jax_engine.py --binary ./jax_engine_trace --steps 32
Compile tests/jax_engine_trace.cu first, with generated JAX constants.
Use --trace FILE to compare a previously exported trace without a GPU.

The real CUDA vector samples actions. The reference replays those actions
through unmodified CraftaxSymbolicEnv.reset/step, called directly without
an enclosing jit/scan. rng, reset_key = split(PRNGKey(seed)); each step uses
rng, step_key = split(rng). The public step performs the gameplay/reset split
itself. The fixture uses eager generation so all nine floors can be compared.

Only listed state fields, full map/item/light arrays, rewards, and dones are
checked. This is not the author's unavailable 140-case differential suite;
it does not compare observations, inventory, mobs, info, or all state fields.
"""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "false"
os.environ["JAX_THREEFRY_PARTITIONABLE"] = "true"
os.environ["JAX_DEFAULT_PRNG_IMPL"] = "threefry2x32"

import jax
import numpy as np
from craftax.craftax.envs.craftax_symbolic_env import CraftaxSymbolicEnv

INT_FIELDS = ["action", "done", "row", "col", "player_level", "player_direction",
              "timestep", "player_food", "player_drink", "player_energy", "player_mana"]
FLOAT_FIELDS = ["reward", "player_health", "player_recover", "player_hunger",
                "player_thirst", "player_fatigue", "player_recover_mana", "light_level"]
RECORD = np.dtype([
    ("ints", "<i4", (11,)), ("floats", "<f4", (8,)), ("state_rng", "<u4", (2,)),
    ("map", "u1", (9, 48, 48)), ("item_map", "u1", (9, 48, 48)),
    ("light_map", "<f4", (9, 48, 48)),
])


def compare(path):
    with path.open("rb") as source:
        header = np.fromfile(source, dtype="<u4", count=3)
        if len(header) != 3 or header[0] != 0x4A415831:
            raise ValueError(f"invalid trace header: {path}")
        seed, steps = map(int, header[1:])
        records = np.fromfile(source, dtype=RECORD)
    if path.stat().st_size != 12 + (steps + 1) * RECORD.itemsize:
        raise ValueError(f"truncated or oversized trace: {path}")
    env = CraftaxSymbolicEnv()
    rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    _, state = env.reset(reset_key)
    reward, done = np.float32(0), False
    dones = 0
    for step, record in enumerate(records):
        action = int(record["ints"][0])
        if step:
            rng, step_key = jax.random.split(rng)
            _, state, reward, done, _ = env.step(step_key, state, action)
            dones += int(done)
        elif action != -1:
            raise ValueError(f"initial record has action {action}, expected -1")
        expected_ints = [action, int(done), *map(int, state.player_position)]
        expected_ints.extend(int(getattr(state, name)) for name in INT_FIELDS[4:])
        expected_floats = [reward] + [getattr(state, name) for name in FLOAT_FIELDS[1:]]
        context = f"seed={seed} step={step} action={action}"
        for name, actual, expected in zip(INT_FIELDS, record["ints"], expected_ints):
            np.testing.assert_array_equal(actual, expected, err_msg=f"{context} field={name}")
        for name, actual, expected in zip(FLOAT_FIELDS, record["floats"], expected_floats):
            np.testing.assert_array_equal(np.asarray(actual, dtype=np.float32).view(np.uint32),
                                          np.asarray(expected, dtype=np.float32).view(np.uint32),
                                          err_msg=f"{context} field={name} float bits")
        np.testing.assert_array_equal(record["state_rng"], np.asarray(state.state_rng),
                                      err_msg=f"{context} field=state_rng")
        for name in ("map", "item_map", "light_map"):
            actual, expected = record[name], np.asarray(getattr(state, name))
            if name == "light_map":
                actual, expected = actual.view(np.uint32), expected.view(np.uint32)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{context} field={name}")
        if step == 0 or step == steps or step % 32 == 0:
            print(f"matched seed={seed} step={step}/{steps}", flush=True)
    print(f"PASS: seed={seed}, reset + {steps} actions, {dones} terminations; "
          "selected state fields and all floor maps match exact bits. "
          "Not a full-state or observation parity claim.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--binary", type=Path)
    source.add_argument("--trace", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 1002187, 2000008])
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    assert jax.__version__ == "0.6.2", jax.__version__
    assert all(device.platform == "cpu" for device in jax.devices())
    if args.trace:
        compare(args.trace)
        return
    if not 0 <= args.steps <= 10000 or any(not 0 <= seed <= 0xFFFFFFFF for seed in args.seeds):
        parser.error("steps must be 0..10000 and seeds must fit uint32")
    with tempfile.TemporaryDirectory(prefix="craftax-engine-") as tmp:
        for seed in args.seeds:
            trace = Path(tmp) / f"seed-{seed}.bin"
            subprocess.run([str(args.binary.resolve()), str(trace), str(seed), str(args.steps)], check=True)
            compare(trace)


if __name__ == "__main__":
    main()
