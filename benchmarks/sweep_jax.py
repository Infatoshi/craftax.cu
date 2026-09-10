#!/usr/bin/env python3
"""Paired CLI sweep. Run with uv run --no-project python benchmarks/sweep_jax.py.

Requires a live exclusive machine lease, Linux CPU affinity, and nvidia-smi.
No GPU work is launched by --help. JSON is rewritten after every trial.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone


def utcnow():
    return datetime.now(timezone.utc)


def command(argv):
    return subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT).strip()


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_bench(stdout, lanes, steps):
    dimensions = re.findall(r"^envs=(\d+) iters=(\d+)\s*$", stdout, re.M)
    timings = re.findall(r"^init ([\d.]+)s\s+bench ([\d.]+)s\s+SPS=\s*([\d.]+)", stdout, re.M)
    if dimensions != [(str(lanes), str(steps))] or len(timings) != 1:
        raise ValueError("Missing, duplicate, or unexpected bench output")
    init, elapsed, sps = map(float, timings[0])
    if not all(math.isfinite(x) for x in (init, elapsed, sps)) or min(init, elapsed) < 0 or sps <= 0:
        raise ValueError("Invalid bench timing")
    # CLI rounds seconds to milliseconds and SPS to whole steps/second.
    inferred = lanes * steps / sps
    if abs(inferred - elapsed) > 0.000501 + inferred / sps:
        raise ValueError("Printed SPS and step time disagree")
    return dict(init_seconds=init, step_seconds=elapsed, sps=sps)


def verify_lease(db, agent):
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5) as conn:
        rows = conn.execute("SELECT agent, resource, lease_expires_at FROM jobs WHERE status='running'").fetchall()
    live = [(a, r, e) for a, r, e in rows if e and datetime.fromisoformat(e) >= utcnow()]
    if not any(a == agent and r == "machine" for a, r, _ in live):
        raise RuntimeError(f"{agent} does not own a live resource=machine lease")
    if any(a != agent for a, _, _ in live):
        raise RuntimeError("Another live compute lease conflicts with exclusive machine timing")
    return next(e for a, r, e in live if a == agent and r == "machine")


def csv_query(kind, fields, gpu=None):
    argv = ["nvidia-smi", f"--query-{kind}=" + ",".join(fields), "--format=csv,noheader,nounits"]
    if gpu is not None:
        argv += ["-i", str(gpu)]
    out = command(argv)
    return [dict(zip(fields, (v.strip() for v in row))) for row in csv.reader(out.splitlines()) if row]


def observe(gpu, own_pid=None):
    # Query every physical GPU: the lease covers the whole machine.
    processes = csv_query("compute-apps", ["gpu_uuid", "pid", "process_name", "used_gpu_memory"])
    samples = csv_query("gpu", ["uuid", "power.draw", "power.limit", "clocks.current.sm", "clocks.current.memory", "temperature.gpu", "utilization.gpu", "memory.used"], gpu)
    sample = dict(at=utcnow().isoformat(), gpu=samples, compute_processes=processes)
    foreign = [p for p in processes if int(p["pid"]) != own_pid]
    own = [p for p in processes if int(p["pid"]) == own_pid]
    sample["own_gpu_mib"] = sum(float(p["used_gpu_memory"]) for p in own if p["used_gpu_memory"].replace(".", "", 1).isdigit())
    sample["foreign_processes"] = foreign
    return sample


def persist(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def summarize(trials):
    result = []
    for mode, lanes in sorted({(t["mode"], t["lanes"]) for t in trials}):
        group = [t for t in trials if (t["mode"], t["lanes"]) == (mode, lanes) and t["status"] == "complete"]
        arms = {name: [t for t in group if t["name"] == name] for name in ("default", "jax")}
        if not all(arms.values()):
            continue
        pairs = []
        for t in arms["default"]:
            other = next((j for j in arms["jax"] if j["trial"] == t["trial"]), None)
            if other:
                pairs.append(other["sps"] / t["sps"])
        if not pairs:
            continue
        result.append(dict(mode=mode, lanes=lanes,
            medians={name: {key: statistics.median(t[key] for t in values) for key in ("sps", "init_seconds", "step_seconds", "sampled_peak_own_gpu_mib")} for name, values in arms.items()},
            paired_fraction=dict(median=statistics.median(pairs), minimum=min(pairs), maximum=max(pairs), values=pairs),
            throughput_range={name: [min(t["sps"] for t in values), max(t["sps"] for t in values)] for name, values in arms.items()}))
    return result


def run_trial(args, trial, env):
    verify_lease(args.lease_db, args.lease_agent)
    before = observe(args.gpu)
    trial["samples"].append(before)
    if before["foreign_processes"]:
        raise RuntimeError("Foreign compute process before trial")
    argv = [str(args.binary), "bench", "--envs", str(trial["lanes"]), "--iters", str(args.steps), "--seed", str(trial["seed"])]
    if trial["name"] == "jax":
        argv.append("--jax")
    trial["command"] = argv
    start = time.monotonic()
    # Temporary files avoid pipe backpressure without reader threads or output loss.
    with tempfile.TemporaryFile(mode="w+") as stdout, tempfile.TemporaryFile(mode="w+") as stderr:
        child = subprocess.Popen(argv, cwd=args.binary.parent, env=env, stdout=stdout, stderr=stderr)
        trial["pid"] = child.pid
        try:
            while True:
                verify_lease(args.lease_db, args.lease_agent)
                sample = observe(args.gpu, child.pid)
                trial["samples"].append(sample)
                if sample["foreign_processes"]:
                    raise RuntimeError("Foreign compute process contaminated trial")
                if any(p["gpu_uuid"] != args.gpu_uuid for p in sample["compute_processes"] if int(p["pid"]) == child.pid):
                    raise RuntimeError("Child used a GPU other than the selected physical GPU")
                if child.poll() is not None:
                    break
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.terminate()  # Only this sweep's own child, never another job.
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            trial["returncode"] = child.returncode
            trial["wall_seconds"] = time.monotonic() - start
            stdout.seek(0)
            stderr.seek(0)
            trial["stdout"] = stdout.read()
            trial["stderr"] = stderr.read()
            trial["sampled_peak_own_gpu_mib"] = max(s["own_gpu_mib"] for s in trial["samples"])
        if child.returncode:
            raise RuntimeError(f"Benchmark exited {child.returncode}")
    trial.update(parse_bench(trial["stdout"], trial["lanes"], args.steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("./craftax_full_cuda"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease-agent", required=True)
    parser.add_argument("--lease-db", type=Path, default=Path(os.environ.get("OVERNIGHT_COMPUTE_STATE", "~/.local/state/overnight-compute")).expanduser() / "overnight-compute.sqlite")
    parser.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi GPU index; inherited CUDA_VISIBLE_DEVICES is preserved")
    parser.add_argument("--envs", nargs="+", type=int, default=[256, 8192, 65536])
    parser.add_argument("--modes", nargs="+", choices=["split", "mega"], default=["split", "mega"])
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 200506, 1337, 420])
    parser.add_argument("--compiler", default="nvcc")
    parser.add_argument("--build-flags", required=True, help="Exact flags used to build both binaries, recorded as supplied")
    args = parser.parse_args()
    if args.steps <= 0 or any(n <= 0 for n in args.envs) or any(s < 0 or s >= 2**64 for s in args.seeds) or args.gpu < 0:
        parser.error("envs and steps must be positive; seeds must fit uint64; GPU must be nonnegative")
    if len(set(args.envs)) != len(args.envs) or len(set(args.modes)) != len(args.modes):
        parser.error("duplicate configurations are not allowed")
    args.binary = args.binary.resolve(strict=True)
    if args.binary.name not in ("craftax_full_cuda", "craftax_full_cuda_compact"):
        parser.error("binary must retain the standard CLI filename so the dispatched companion is identifiable")
    companion = args.binary.with_name("craftax_full_cuda_compact_jax" if "compact" in args.binary.name else "craftax_full_cuda_jax")
    sources = [args.binary.parent / "craftax_full.cu", args.binary.parent / "full_mode.h"]
    sources += sorted((args.binary.parent / "jax").glob("*.cuh"))
    sources += [args.binary.parent / "jax/generated/reference_constants.cuh", args.binary.parent / "jax/generate_constants.py"]
    sources += [args.binary.parent / "gradient_table.bin"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRAFTAX_")}
    env.update(CRAFTAX_CU_LAZY="1", CRAFTAX_CU_DESCEND_BONUS="1", CRAFTAX_CU_CURR_P="0", CRAFTAX_CU_CURR_MAXF="2")
    affinity = sorted(os.sched_getaffinity(0))[:8]
    if len(affinity) < 8:
        parser.error("eight available logical CPUs required")
    os.sched_setaffinity(0, affinity)
    data = dict(date=utcnow().isoformat(), status="running", comparison_valid=False,
        benchmark="cu_run_bench, random actions, auto-reset, lazy floors; same seeds do not imply equivalent worlds",
        observations="compact" if "compact" in args.binary.name else "packed843",
        trials_per_pair=len(args.seeds), steps_per_trial=args.steps, seeds=args.seeds,
        order="alternating AB/BA per seed; same seed within each pair; default=A, jax=B",
        cpu_affinity=affinity, build_flags_supplied=args.build_flags,
        environment={k: v for k, v in env.items() if k.startswith("CRAFTAX_") or k == "CUDA_VISIBLE_DEVICES"},
        cleared_craftax_keys=sorted(k for k in os.environ if k.startswith("CRAFTAX_")),
        gpu_observation="Exclusive machine lease checked before and during trials; all physical GPUs checked for foreign compute processes; target GPU sampled about every 0.5 seconds. Sampled memory may miss short allocations.",
        sampling_interval_seconds=0.5, lease_agent=args.lease_agent, lease_db=str(args.lease_db), trials=[], summary=[])
    data["wall_time_note"] = "Observed child lifetime including process launch and final monitoring query; SPS comes only from CLI's synchronized timed steps, excluding initialization and warmup."
    persist(args.output, data)
    try:
        data["lease_expires_at"] = verify_lease(args.lease_db, args.lease_agent)
        data["binary_sha256"] = {str(p): sha256(p) for p in [args.binary, companion]}
        data["source_sha256"] = {str(p.relative_to(args.binary.parent)): sha256(p) for p in sources}
        data["compiler_identity"] = command([args.compiler, "--version"])
        data["git_head"] = command(["git", "-C", str(args.binary.parent), "rev-parse", "HEAD"])
        data["git_status"] = command(["git", "-C", str(args.binary.parent), "status", "--short"])
        data["gpu_identity"] = csv_query("gpu", ["index", "uuid", "name", "driver_version", "memory.total", "power.limit"], args.gpu)
        args.gpu_uuid = data["gpu_identity"][0]["uuid"]
        if "3090" not in data["gpu_identity"][0]["name"]:
            raise RuntimeError("Selected physical GPU is not a 3090")
        if env.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
            raise RuntimeError("CUDA_VISIBLE_DEVICES must be the selected GPU's exact full UUID")
        for mode in args.modes:
            env["CRAFTAX_CU_MEGA"] = "1" if mode == "mega" else "0"
            for lanes in args.envs:
                for index, seed in enumerate(args.seeds):
                    for name in (["default", "jax"] if index % 2 == 0 else ["jax", "default"]):
                        trial = dict(name=name, mode=mode, lanes=lanes, trial=index, seed=seed, steps=args.steps, status="running", started_at=utcnow().isoformat(), samples=[], environment={k: v for k, v in env.items() if k.startswith("CRAFTAX_")})
                        data["trials"].append(trial)
                        persist(args.output, data)
                        try:
                            run_trial(args, trial, env)
                            trial["status"] = "complete"
                        except BaseException as exc:
                            trial.update(status="failed", error=str(exc))
                            raise
                        finally:
                            data["summary"] = summarize(data["trials"])
                            persist(args.output, data)
                        print(f"{len(data['trials'])}: {mode} {lanes} seed={seed} {name} SPS={trial['sps']:.0f}", flush=True)
        if any(sha256(Path(p)) != digest for p, digest in data["binary_sha256"].items()):
            raise RuntimeError("Binary changed during sweep")
        if any(sha256(args.binary.parent / p) != digest for p, digest in data["source_sha256"].items()):
            raise RuntimeError("Source or constants changed during sweep")
        data.update(status="complete", comparison_valid=True)
    except BaseException as exc:
        data.update(status="failed", error=str(exc), comparison_valid=False)
        raise
    finally:
        data["finished_at"] = utcnow().isoformat()
        persist(args.output, data)


if __name__ == "__main__":
    main()
