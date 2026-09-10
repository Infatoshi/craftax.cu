"""GPU integration checks for the real full CUDA CLI, not a performance test.

Run under the machine's GPU lease:
uv run --no-project python tests/test_full_cli.py --binary ./craftax_full_cuda
Optionally pass --baseline /path/to/an/upstream/binary for a trajectory check.
The same script supports ./craftax_full_cuda_compact with its companion.
"""

import argparse
import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import struct
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--host-only", action="store_true",
                        help="check actual CLI dispatch without initializing CUDA")
    args = parser.parse_args()
    binary = args.binary.resolve()
    companion = binary.with_name(binary.name + "_jax")
    checks = 0
    # Clear tuning overrides so inherited shell settings cannot change this test.
    env = {key: value for key, value in os.environ.items() if not key.startswith("CRAFTAX_")}
    env.update(CRAFTAX_CU_LAZY="1", CRAFTAX_CU_MEGA="0",
               CRAFTAX_CU_CURR_P="0", CRAFTAX_CU_DESCEND_BONUS="1")

    def run(executable, *options, success=True, mega=False):
        nonlocal checks
        process_env = dict(env, CRAFTAX_CU_MEGA="1" if mega else "0")
        result = subprocess.run([str(executable), *map(str, options)], env=process_env,
                                capture_output=True, text=True, cwd="/", timeout=180)
        assert (result.returncode == 0) == success, (options, result.stdout, result.stderr)
        checks += 1
        return result

    def trajectory(executable, *flags, mega=False):
        result = run(executable, "hash", "--envs", 32, "--steps", 128,
                     "--seed", 42, *flags, mega=mega)
        match = re.search(r"trajectory_hash (0x[0-9a-f]+)", result.stdout)
        assert match, result.stdout
        return match[1]

    assert "--jax" in run(binary, "--help").stderr
    for flags, identity in (([], "engine=default;"), (["--jax"], "engine=jax;")):
        result = run(binary, "invalid-command", *flags, success=False)
        assert identity in result.stderr, result.stderr
    if args.host_only:
        print(f"PASS: {checks} real CLI help/dispatch checks; GPU not used", flush=True)
        return
    default = trajectory(binary)
    jax = trajectory(binary, "--jax")
    assert default != jax, "--jax did not change the trajectory"
    assert trajectory(companion) == jax, "CLI dispatch changed the companion's behavior"
    assert trajectory(binary, "--jax", mega=True) == jax, "JAX split/mega divergence"
    assert trajectory(binary, mega=True) == default, "default split/mega divergence"
    if args.baseline:
        assert trajectory(args.baseline.resolve()) == default, "default trajectory regression"
    print(f"matched CLI trajectories: default={default}, jax={jax}", flush=True)

    with tempfile.TemporaryDirectory(prefix="craftax-cli-") as directory:
        tmp = Path(directory)
        for use_jax in (False, True):
            flags = ["--jax"] if use_jax else []
            weights = tmp / ("jax.bin" if use_jax else "default.bin")
            run(binary, "runhash", "--envs", 32, "--steps", 4, *flags)
            run(binary, "train", "--envs", 32, "--horizon", 4, "--iters", 1,
                "--epochs", 1, "--minibatches", 1, "--save", weights, *flags)
            assert weights.is_file() and weights.stat().st_size > 24
            with weights.open("rb") as saved:
                magic, hidden, layers, count, saved_jax, identity_size = struct.unpack(
                    "<6I", saved.read(24))
                assert magic == 0x32574643 and saved_jax == int(use_jax)
                assert hidden > 0 and layers > 0 and count > 0
                saved.read(identity_size)
                values = array.array("f")
                values.frombytes(saved.read())
                assert len(values) == count and all(math.isfinite(value) for value in values), \
                    "training saved nonfinite or incomplete weights"
            frames, levels = tmp / "frames.bin", tmp / "levels.bin"
            run(binary, "play", "--load", weights, "--envs", 32, "--steps", 2,
                "--record-env", 0, "--frames", frames, "--levels", levels, *flags)
            assert frames.stat().st_size > 0 and levels.stat().st_size == 64
            for output in (frames, levels):
                metadata = json.loads(Path(str(output) + ".meta.json").read_text())
                assert metadata["jax"] is use_jax and metadata["seed"] == 42
            wrong_flags = [] if use_jax else ["--jax"]
            rejected = run(binary, "play", "--load", weights, "--envs", 32,
                           "--steps", 1, *wrong_flags, success=False)
            assert "incompatible checkpoint" in rejected.stderr
            print(f"matched training/save/replay mode: jax={use_jax}", flush=True)
    print(f"PASS: {checks} real CLI checks; no performance claim", flush=True)


if __name__ == "__main__":
    main()
