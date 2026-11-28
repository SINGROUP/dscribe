"""Performs benchmark measurements in a separate process.

This file is run as a script (not with ``-m``) so that the repository root is not
put on ``sys.path``. ``dscribe`` is thus imported from whatever environment the
interpreter belongs to, which makes it possible to benchmark e.g. an older
checkout installed in another virtual environment. The ``benchmarks`` package
itself is loaded from this file's directory.

Usage:
    python worker.py probe <out.json>
    python worker.py series <json config>

The series config holds: case, system, sizes (list of supercell repeats n, in
increasing order), repeats (the total number of timed calls per size) and
time_budget (see benchmarks/run.py). One process measures the sizes one after
the other, so that the start-up and import costs are paid only once. Each result
is printed to stdout as a line starting with RESULT_PREFIX as soon as it is
ready. The worker stops after an error or after a size whose first call took
longer than the time budget. Where the memory peak cannot be reset between
measurements (see PeakMemory), it stops after one size and the caller starts a
new process for the rest.
"""

import ctypes
import gc
import importlib.util
import json
import os
import platform
import resource
import sys
import time
import traceback
from pathlib import Path

import ase
import numpy
import scipy

import dscribe
import dscribe.descriptors  # Imported here so that it is not timed as "init".
import dscribe.ext

RESULT_PREFIX = "@@RESULT "


def _load_benchmarks_package():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "benchmarks", here / "__init__.py", submodule_search_locations=[str(here)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmarks"] = module
    spec.loader.exec_module(module)


def max_rss_bytes() -> int:
    """Peak resident set size of this process so far."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return rss if sys.platform == "darwin" else rss * 1024


def _proc_status(field: str) -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def exact_peak_supported() -> bool:
    """Whether the kernel's peak RSS counter can be reset (Linux)."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return _proc_status("VmHWM") is not None


def release_memory() -> None:
    """Returns freed memory to the OS, so that memory kept by the allocator
    from earlier measurements in this process does not hide part of the next
    peak. Only possible with glibc; elsewhere this only collects garbage."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class PeakMemory:
    """Measures the peak RSS reached during a block of code.

    On Linux the kernel's high-water mark (VmHWM) is reset to the current RSS
    right before the block, so the result is not affected by earlier
    allocations (e.g. the warm-up call). Elsewhere it falls back to
    ru_maxrss, which can only report growth beyond the process-wide peak.
    """

    def __enter__(self):
        gc.collect()
        self.exact = False
        try:
            Path("/proc/self/clear_refs").write_text("5")
            self.baseline = _proc_status("VmRSS")
            self.exact = self.baseline is not None
        except OSError:
            pass
        if not self.exact:
            self.baseline = max_rss_bytes()
        return self

    def __exit__(self, *exc):
        self.peak = _proc_status("VmHWM") if self.exact else max_rss_bytes()
        self.delta = max(self.peak - self.baseline, 0)
        return False


def probe() -> dict:
    """Information about the dscribe installation used by this interpreter."""
    return {
        "dscribe_file": str(Path(dscribe.__file__).resolve()),
        "dscribe_version": dscribe.__version__,
        "ext_file": str(Path(dscribe.ext.__file__).resolve()),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "ase": ase.__version__,
    }


def measure(
    case: str,
    system: str,
    n: int,
    repeats: int,
) -> dict:
    case_name, system_type = case, system
    # Only importable after _load_benchmarks_package().
    from benchmarks.cases import CASES  # noqa: PLC0415
    from benchmarks.systems import build_system  # noqa: PLC0415

    case = CASES[case_name]
    release_memory()

    t0 = time.perf_counter()
    atoms = build_system(n, system_type)
    t_build = time.perf_counter() - t0
    n_atoms = len(atoms)

    t0 = time.perf_counter()
    descriptor = case.build(system_type, n_atoms)
    t_init = time.perf_counter() - t0

    # Warm-up call on the smallest system: triggers lazy imports, JIT
    # compilation and other one-off costs so that they are not attributed to
    # the measured call.
    t0 = time.perf_counter()
    descriptor.create(build_system(1, system_type), n_jobs=1, **case.create_kwargs)
    t_warmup = time.perf_counter() - t0

    with PeakMemory() as mem:
        t0 = time.perf_counter()
        output = descriptor.create(atoms, n_jobs=1, **case.create_kwargs)
        t_first = time.perf_counter() - t0

    output_info = {
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "nbytes": int(output.nbytes),
    }
    del output

    # A fixed number of timed calls in total (the first one included); the
    # best time is reported.
    repeat_times, repeat_deltas = [], []
    for _ in range(repeats - 1):
        with PeakMemory() as rep_mem:
            t0 = time.perf_counter()
            output = descriptor.create(atoms, n_jobs=1, **case.create_kwargs)
            repeat_times.append(time.perf_counter() - t0)
        repeat_deltas.append(rep_mem.delta)
        del output

    all_times = [t_first, *repeat_times]
    return {
        "n_atoms": n_atoms,
        "timings": {
            "build_system": t_build,
            "init": t_init,
            "warmup": t_warmup,
            "create_first": t_first,
            "create_repeats": repeat_times,
            "create_best": min(all_times),
            "create_median": sorted(all_times)[len(all_times) // 2],
        },
        "memory": {
            # Peak RSS increase during the first measured call, relative to the
            # RSS right before it.
            "peak_rss_delta": mem.delta,
            "baseline_rss": mem.baseline,
            "peak_rss": mem.peak,
            # True if the peak was reset before the call (Linux); otherwise
            # the delta only shows growth beyond the earlier process peak.
            "exact_peak": mem.exact,
            # The same for the repeated calls; growth here hints at leaks.
            "repeat_peak_rss_deltas": repeat_deltas,
            "process_max_rss": max_rss_bytes(),
        },
        "output": output_info,
        "worker_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "MALLOC_MMAP_THRESHOLD_",
            )
        },
    }


def series(case: str, system: str, sizes: list[int], repeats: int, time_budget: float):
    one_per_process = not exact_peak_supported()
    for index, n in enumerate(sizes):
        try:
            result = measure(case, system, n, repeats)
            result["process"] = {"pid": os.getpid(), "index": index}
            item = {"n": n, "status": "ok", "result": result}
        except Exception:
            item = {"n": n, "status": "error", "error": traceback.format_exc()}
        print(RESULT_PREFIX + json.dumps(item), flush=True)
        if item["status"] != "ok":
            break
        if result["timings"]["create_first"] > time_budget or one_per_process:
            break


def main(argv: list[str]) -> None:
    mode = argv[0]
    if mode == "probe":
        with open(argv[1], "w") as f:
            json.dump(probe(), f)
    elif mode == "series":
        _load_benchmarks_package()
        series(**json.loads(argv[1]))
    else:
        raise SystemExit(f"Unknown mode '{mode}'.")


if __name__ == "__main__":
    main(sys.argv[1:])
