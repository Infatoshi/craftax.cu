"""CPU-only CLI dispatch and checkpoint compatibility tests.

Run with uv run --no-project python tests/test_full_mode.py.
"""

import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = r'''
#include "full_mode.h"
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (!strcmp(argv[1], "dispatch")) return cf_select_engine(true, argv);
    if (!strcmp(argv[1], "default")) return cf_select_engine(false, argv);
    if (argc != 3) return 2;
    if (!strcmp(argv[1], "metadata")) return !cf_write_replay_metadata(argv[2], 42);
    bool write = !strcmp(argv[1], "write");
    FILE* f = fopen(argv[2], write ? "wb" : "rb");
    if (!f) return 2;
    bool ok = write ? cf_write_weight_header(f, 256, 2, 123)
                    : cf_read_weight_header(f, 256, 2, 123);
    fclose(f);
    return !ok;
}
'''


def main():
    checks = 0
    with tempfile.TemporaryDirectory(prefix="craftax-mode-") as directory:
        tmp = Path(directory)
        source = tmp / "fixture.cpp"
        source.write_text(FIXTURE)
        default, jax = tmp / "default", tmp / "jax"
        for binary, flags in ((default, []), (jax, ["-DCRAFTAX_JAX"])):
            subprocess.run(["c++", "-std=c++17", "-I", str(ROOT), *flags,
                            str(source), "-o", str(binary)], check=True)

        def run(binary, *args, success=True):
            nonlocal checks
            result = subprocess.run([str(binary), *map(str, args)], capture_output=True,
                                    text=True, cwd="/")
            assert (result.returncode == 0) == success, (args, result.stderr)
            checks += 1
            return result

        # Default needs neither the companion nor generated JAX assets.
        run(default, "default")
        error = run(default, "dispatch", success=False)
        assert "make full-jax" in error.stderr
        run(jax, "dispatch")  # The companion must not dispatch recursively.
        companion = tmp / "craftax_full_cuda_jax"
        companion.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 37\n')
        companion.chmod(0o755)
        result = run(default, "dispatch", "--load", "file with spaces.bin", success=False)
        assert result.returncode == 37
        assert result.stdout.splitlines() == ["dispatch", "--load", "file with spaces.bin"]

        for writer, reader in ((default, jax), (jax, default)):
            path = tmp / "weights.bin"
            run(writer, "write", path)
            run(writer, "read", path)
            run(reader, "read", path, success=False)
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            run(writer, "read", path, success=False)
            path.write_bytes(data[:20])
            run(writer, "read", path, success=False)

        legacy = tmp / "legacy.bin"
        legacy.write_bytes(struct.pack("<4I", 0x31574643, 256, 2, 123))
        run(default, "read", legacy)
        run(jax, "read", legacy, success=False)
        for binary, expected in ((default, False), (jax, True)):
            replay = tmp / "frames.bin"
            run(binary, "metadata", replay)
            metadata = json.loads(Path(str(replay) + ".meta.json").read_text())
            assert metadata["jax"] is expected and metadata["seed"] == 42
            assert ("jax=0.6.2" in metadata["engine"]) == expected
    print(f"PASS: {checks} dispatch, checkpoint and replay metadata checks")


if __name__ == "__main__":
    main()
