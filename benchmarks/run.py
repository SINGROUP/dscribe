"""Runs the scaling benchmark and persists every measurement as it completes."""

import datetime
import hashlib
import json
import os
import platform
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from benchmarks.cases import select_cases
from benchmarks.storage import (
    load_run,
    measurement_path,
    read_json,
    write_json_atomic,
)
from benchmarks.systems import DEFAULT_REPEATS, SYSTEM_TYPES, n_atoms_for

WORKER = Path(__file__).resolve().parent / "worker.py"
RESULT_PREFIX = "@@RESULT "  # Must match worker.RESULT_PREFIX.
# Increment when the measurement methodology changes in a way that makes new
# results incomparable with stored ones. Stored results with another version
# are not reused.
# 2: several sizes per worker process, fixed glibc mmap threshold.
METHOD_VERSION = 2
WORKER_ENV = {
    # Serial execution.
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    # A fixed mmap threshold turns off glibc's adaptive threshold. Otherwise
    # large allocations are served from the heap or with mmap depending on
    # what was allocated and freed before, which makes the measured peak
    # memory depend on the history of the process (e.g. 59 vs 83 MiB for the
    # same call). With a fixed threshold, large blocks are always mmapped and
    # returned to the OS when freed. Ignored by other C libraries.
    "MALLOC_MMAP_THRESHOLD_": "131072",
}
# Paths whose changes affect the measured code.
TRACKED_PATHS = ["dscribe", "setup.py", "pyproject.toml"]


def _worker_env() -> dict:
    env = dict(os.environ)
    env.update(WORKER_ENV)
    # Make sure the worker never imports from the current directory.
    env.pop("PYTHONPATH", None)
    return env


def run_probe(python: str):
    """Runs the worker in probe mode and returns (status, result, stderr)."""
    with tempfile.TemporaryDirectory(prefix="dscribe-bench-") as tmp:
        out = Path(tmp) / "result.json"
        try:
            proc = subprocess.run(
                [python, str(WORKER), "probe", str(out)],
                env=_worker_env(),
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else e.stderr
            return "timeout", None, stderr or ""
        if proc.returncode != 0 or not out.exists():
            msg = proc.stderr
            if proc.returncode < 0:
                msg += f"\nKilled by signal {-proc.returncode} (out of memory?)"
            return "error", None, msg
        return "ok", read_json(out), proc.stderr


def iter_series(python: str, config: dict, timeout: float):
    """Runs a worker over config["sizes"] and yields one (status, item, stderr,
    elapsed) tuple per finished size, in order.

    status is "ok" or "error" for results reported by the worker (item is the
    reported result). If the process dies or a size takes longer than
    `timeout`, a final "error" or "timeout" tuple with item None is yielded for
    the size that was being measured. The process is killed if the consumer
    stops iterating early.
    """
    with tempfile.TemporaryDirectory(prefix="dscribe-bench-") as tmp:
        stderr_path = Path(tmp) / "stderr.txt"
        with open(stderr_path, "w") as stderr_file:
            proc = subprocess.Popen(
                [python, str(WORKER), "series", json.dumps(config)],
                env=_worker_env(),
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
            )

        def stderr_text() -> str:
            return stderr_path.read_text(errors="replace")

        lines = queue.Queue()

        def read_stdout():
            for line in proc.stdout:
                if line.startswith(RESULT_PREFIX):
                    lines.put(json.loads(line[len(RESULT_PREFIX) :]))
            lines.put(None)

        threading.Thread(target=read_stdout, daemon=True).start()
        try:
            last = time.perf_counter()
            while True:
                try:
                    item = lines.get(timeout=timeout)
                except queue.Empty:
                    proc.kill()
                    proc.wait()
                    msg = stderr_text() + f"\nNo result within --timeout {timeout} s."
                    yield "timeout", None, msg, time.perf_counter() - last
                    return
                now = time.perf_counter()
                elapsed, last = now - last, now
                if item is None:
                    returncode = proc.wait()
                    if returncode != 0:
                        msg = stderr_text()
                        if returncode < 0:
                            msg += f"\nKilled by signal {-returncode} (out of memory?)"
                        yield "error", None, msg, elapsed
                    return
                yield item["status"], item, item.get("error", ""), elapsed
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def git_info(dscribe_file: str) -> dict:
    """Commit information for the checkout that contains the imported dscribe."""
    pkg_dir = Path(dscribe_file).parent
    try:
        repo = Path(_git(pkg_dir, "rev-parse", "--show-toplevel").strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit(
            f"The imported dscribe ({pkg_dir}) is not inside a git checkout. "
            "Install dscribe in editable mode from a git checkout."
        )
    sha, subject, date = (
        _git(repo, "log", "-1", "--format=%H%x00%s%x00%cI").strip().split("\0")
    )
    status = _git(repo, "status", "--porcelain", "--", *TRACKED_PATHS)
    dirty = bool(status.strip())
    diff_hash = None
    if dirty:
        h = hashlib.sha256(_git(repo, "diff", "HEAD", "--", *TRACKED_PATHS).encode())
        untracked = _git(
            repo, "ls-files", "--others", "--exclude-standard", "--", *TRACKED_PATHS
        ).split()
        for name in sorted(untracked):
            h.update(name.encode())
            h.update((repo / name).read_bytes())
        diff_hash = h.hexdigest()
    return {
        "repo": str(repo),
        "sha": sha,
        "subject": subject,
        "date": date,
        "dirty": dirty,
        "dirty_status": status.splitlines(),
        "diff_sha256": diff_hash,
    }


def check_extension_fresh(repo: Path, ext_file: Path) -> None:
    """Refuses to run if the compiled extension is older than its sources."""
    sources = [
        p
        for pattern in ("*.cpp", "*.h", "*.hpp")
        for p in (repo / "dscribe" / "ext").glob(pattern)
    ]
    if not sources:
        return
    newest = max(sources, key=lambda p: p.stat().st_mtime)
    if ext_file.stat().st_mtime < newest.stat().st_mtime:
        raise SystemExit(
            f"The compiled extension {ext_file} is older than {newest}.\n"
            "Rebuild it first, e.g. with: uv sync --reinstall-package dscribe\n"
            "(or pass --skip-ext-check if you know the build is up to date)."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or "unknown"


def _normalize(obj):
    """Round-trips through JSON so that stored and current params compare equal."""
    return json.loads(json.dumps(obj))


def _sizes(args) -> list[int]:
    repeats = (
        [int(s) for s in args.sizes.split(",")] if args.sizes else list(DEFAULT_REPEATS)
    )
    if args.max_atoms:
        repeats = [n for n in repeats if n_atoms_for(n) <= args.max_atoms]
    return sorted(set(repeats))


def _fmt_bytes(b: float) -> str:
    return f"{b / 2**20:8.1f} MiB"


def prepare_run(args) -> tuple[Path, dict]:
    """Identifies the code under test and creates/updates the run metadata."""
    python = args.python or sys.executable
    status, env_info, stderr = run_probe(python)
    if status != "ok":
        raise SystemExit(f"Could not import dscribe with {python}:\n{stderr}")

    commit = git_info(env_info["dscribe_file"])
    if commit["dirty"] and not args.allow_dirty:
        raise SystemExit(
            "The dscribe sources have uncommitted changes:\n  "
            + "\n  ".join(commit["dirty_status"])
            + "\nCommit them, or pass --allow-dirty to benchmark the working tree."
        )
    ext_file = Path(env_info["ext_file"])
    if not args.skip_ext_check:
        check_extension_fresh(Path(commit["repo"]), ext_file)

    run_id = commit["sha"][:12]
    if commit["dirty"]:
        run_id += f"-dirty-{commit['diff_sha256'][:8]}"
    machine = args.machine or socket.gethostname()
    run_dir = Path(args.results_dir) / machine / run_id
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    meta = {
        "run_id": run_id,
        "label": args.label,
        "machine": machine,
        "hostname": socket.gethostname(),
        "cpu": _cpu_model(),
        "platform": platform.platform(),
        "commit": commit,
        "environment": env_info,
        "ext_sha256": _sha256_file(ext_file),
        "worker_env": WORKER_ENV,
        "created": now,
    }
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        old = read_json(meta_path)
        for key in ("ext_sha256", "cpu"):
            if old.get(key) != meta[key]:
                print(
                    f"WARNING: '{key}' differs from the earlier session of run {run_id} "
                    f"({old.get(key)} vs {meta[key]}). Results in this run may not "
                    "be comparable."
                )
        for key in ("python", "numpy", "scipy", "ase", "dscribe_version"):
            if old.get("environment", {}).get(key) != env_info.get(key):
                print(f"WARNING: '{key}' version differs from the earlier session.")
        meta["created"] = old.get("created", meta["created"])
        meta["label"] = args.label or old.get("label")
        meta["sessions"] = [*old.get("sessions", []), now]
    else:
        meta["sessions"] = [now]
    write_json_atomic(meta_path, meta)
    return run_dir, meta


def cmd_run(args) -> None:
    cases = select_cases(args.descriptor)
    systems = args.system or list(SYSTEM_TYPES)
    sizes = _sizes(args)
    python = args.python or sys.executable
    run_dir, meta = prepare_run(args)
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    settings = {"repeats": args.repeats}

    print(f"Run {meta['run_id']}: {meta['commit']['subject']}")
    print(f"Machine {meta['machine']} ({meta['cpu']}), results in {run_dir}")

    for case in cases:
        for system in [s for s in systems if s in case.systems]:
            todo = _pending_sizes(args, run_dir, case, system, sizes)
            _measure_series(args, python, meta, run_dir, case, system, todo, settings)

    if not args.no_plot:
        _plot_results(run_dir, cases)


def _prefix(case, system: str, n_atoms: int) -> str:
    return f"{case.name:15s} {system:8s} N={n_atoms:6d}"


def _pending_sizes(args, run_dir: Path, case, system: str, sizes: list[int]):
    """Sizes that still need to be measured, considering the stored results."""
    todo = []
    for n in sizes:
        n_atoms = n_atoms_for(n)
        path = measurement_path(run_dir, case.name, system, n_atoms)
        if not path.exists() or args.force:
            todo.append(n)
            continue
        rec = read_json(path)
        prefix = _prefix(case, system, n_atoms)
        if rec.get("method_version") != METHOD_VERSION:
            print(
                f"{prefix}  stored with another measurement method version, "
                "skipping (use --force to re-run)"
            )
            break
        if rec.get("params") != _normalize(case.init_kwargs(system, n_atoms)):
            print(
                f"{prefix}  stored with different parameters, "
                "skipping (use --force to re-run)"
            )
            break
        if rec["status"] == "ok":
            print(f"{prefix}  cached  {rec['timings']['create_best']:10.4f} s")
            if rec["timings"]["create_first"] > args.time_budget:
                break
            continue
        if not args.retry_failed:
            print(f"{prefix}  cached  {rec['status']} (use --retry-failed)")
            break
        todo.append(n)
    return todo


def _measure_series(args, python, meta, run_dir, case, system, todo, settings):
    """Measures the given sizes, in as few worker processes as possible, and
    stores each result as soon as it arrives."""
    while todo:
        config = {
            "case": case.name,
            "system": system,
            "sizes": todo,
            "time_budget": args.time_budget,
            **settings,
        }
        progressed = False
        for status, item, stderr, elapsed in iter_series(python, config, args.timeout):
            n = todo.pop(0)
            progressed = True
            n_atoms = n_atoms_for(n)
            prefix = _prefix(case, system, n_atoms)
            record = {
                "run_id": meta["run_id"],
                "case": case.name,
                "family": case.family,
                "descriptor_class": case.cls,
                "system": system,
                "n_atoms": n_atoms,
                "supercell_repeat": n,
                "status": status,
                "method_version": METHOD_VERSION,
                "params": _normalize(case.init_kwargs(system, n_atoms)),
                "create_kwargs": _normalize(case.create_kwargs),
                "settings": settings,
                "elapsed": elapsed,
                "timestamp": datetime.datetime.now()
                .astimezone()
                .isoformat(timespec="seconds"),
            }
            if status == "ok":
                record.update(item["result"])
            else:
                record["error"] = stderr[-5000:]
            write_json_atomic(
                measurement_path(run_dir, case.name, system, n_atoms), record
            )

            if status != "ok":
                last = stderr.strip().splitlines()[-1:] or [""]
                print(f"{prefix}  {status.upper()}: {last[0]}")
                return
            t = record["timings"]
            mem = record["memory"]["peak_rss_delta"]
            print(
                f"{prefix}  {t['create_best']:10.4f} s  "
                f"peak +{_fmt_bytes(mem)}  "
                f"(first {t['create_first']:.4f} s, {1 + len(t['create_repeats'])} calls)"
            )
            if t["create_first"] > args.time_budget:
                print(f"{prefix}  exceeded time budget, skipping larger sizes")
                return
        if not progressed:
            raise SystemExit("The benchmark worker exited without producing results.")


def _plot_results(run_dir: Path, cases) -> None:
    """Stores the plots of the measured cases with the results of the run."""
    try:
        from benchmarks.plot import plot_run, plots_dir  # noqa: PLC0415

        run = load_run(run_dir)
        paths = plot_run(run, cases)
    except ImportError as e:
        print(f"Plots not created ({e}). Install matplotlib and run 'plot' later.")
        return
    if paths:
        print(f"Plots: {plots_dir(run)}")


def add_arguments(parser) -> None:
    parser.add_argument(
        "-d",
        "--descriptor",
        nargs="+",
        help="Case or family names (e.g. soap mbtr_k3 mbtr). Default: all.",
    )
    parser.add_argument(
        "-s", "--system", nargs="+", choices=SYSTEM_TYPES, help="Default: both."
    )
    parser.add_argument(
        "--sizes",
        help="Comma-separated supercell repeats n (n_atoms = 8 n^3). Default: 1..10.",
    )
    parser.add_argument(
        "--max-atoms", type=int, help="Only run sizes with at most this many atoms."
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed create() calls per size (default: 3). The best "
        "time is reported.",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=60.0,
        help="Stop scanning larger sizes after a create() slower than this "
        "(s, default: 60).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Hard limit for one measurement subprocess (s, default: 1800).",
    )
    parser.add_argument("--label", help="Human-readable label, e.g. 'baseline'.")
    parser.add_argument("--force", action="store_true", help="Re-run stored results.")
    parser.add_argument(
        "--retry-failed", action="store_true", help="Re-run stored errors/timeouts."
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow uncommitted changes in dscribe; the run id gets a diff hash.",
    )
    parser.add_argument(
        "--skip-ext-check",
        action="store_true",
        help="Do not check that the compiled extension is newer than its sources.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not store plots of the measured cases with the results.",
    )
    parser.add_argument(
        "--python",
        help="Interpreter whose dscribe is benchmarked (default: the current one).",
    )
