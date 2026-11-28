# Scaling benchmark

Measures how the wall time and peak memory of `create()` scale with the number of
atoms, for every descriptor, in finite and periodic systems. Results are stored
per git commit, so different states of the code can be compared.

```sh
uv run python -m benchmarks list                        # cases and stored runs
uv run python -m benchmarks run                         # everything
uv run python -m benchmarks run -d soap --label baseline
uv run python -m benchmarks run -d mbtr -s periodic --max-atoms 1000
uv run python -m benchmarks plot -d soap --runs baseline  # re-create stored plots
```

`-d` accepts case names (`mbtr_k3`) or family names (`mbtr` = all MBTR cases).
`python -m benchmarks <command> --help` lists all options.

## Typical workflow

1. Commit the current state, then run the benchmark for the descriptor you
   are working on: `run -d soap --label baseline`.
2. Make changes, commit, rebuild the extension if C++ changed
   (`uv sync --reinstall-package dscribe`), then run it again: `run -d soap`.
   To measure uncommitted work, add `--allow-dirty`. The run is then stored as
   `<sha>-dirty-<diff hash>`.
3. Compare the plots of the two runs side by side (see [Plots](#plots)).

## Systems

Every system is an `n×n×n` supercell of cubic rock-salt NaCl (8 atoms per cell,
so N = 8, 64, 216, …, 8000 for n = 1…10). The atoms are slightly displaced with a
fixed seed. The cell is exactly cubic at every size, which keeps the surface
(and the number of periodic images within the cutoff) as small as possible. The
finite system contains the same atoms with `pbc=False`.

## What is measured

All sizes of a (case, system) pair are measured one after the other in a single
worker process, so that the start-up and import costs (several seconds, mostly
`import dscribe.descriptors`) are paid only once. Each result is sent back and
stored as soon as it is ready. Where the memory peak cannot be reset between
measurements (anything other than Linux), each size gets its own process. The
worker runs with `n_jobs=1`, the BLAS/OpenMP threads set to 1 and a fixed glibc
mmap threshold (see Memory below). For each size:

- **Warm-up**: one `create()` on the 8-atom system, so that lazy imports, JIT
  compilation etc. are not counted.
- **Time**: `--repeats` (3) timed calls per size; the plots use the best one.
  More repeats give more stable times for very fast calls, at the cost of run
  time.
- **Memory**: the peak RSS increase during the first measured call, relative to
  the RSS just before it. On Linux the kernel's peak counter is reset first
  (`/proc/self/clear_refs`), so the value is exact up to page granularity.
  Elsewhere `ru_maxrss` is used, which only reports growth beyond the earlier
  peak of the process. Before each size, freed memory is returned to the OS
  (`malloc_trim`). The worker sets `MALLOC_MMAP_THRESHOLD_`, which turns off
  glibc's adaptive mmap threshold. Without it, the same call can peak at e.g.
  59 or 83 MiB depending on what the process allocated before. The peaks of
  the repeated calls are stored too.
- The size of the returned array, to tell output memory apart from working
  memory.

Sizes are scanned in increasing order. When a single `create()` takes longer
than `--time-budget` (60 s), fails or exceeds `--timeout` (1800 s), larger sizes
of that case/system are skipped.

## Plots

Plots are part of the results of a run. When `run` finishes, it stores one
figure per measured case in `benchmarks/results/<machine>/<run id>/plots/`, as
`<case>.png` and `<case>.pdf`. `--no-plot` skips this. `plot` re-creates them,
by default for all runs of the machine; `--runs` selects runs, and `--show`
opens the figures.

Each figure shows a single run. The title names the commit, the label and the
machine. The rows show wall time and peak memory increase against the number
of atoms on linear axes. Finite (blue, circles) and periodic (orange, squares)
results share the same axes. Faint O(N) and O(N²) curves start from the origin
and pass through the measured point with the most atoms: data that follows the
straight line scales linearly, data that bends towards the parabola
quadratically. The dotted line shows the size of the returned array.

To compare runs, put their figures side by side. The x-axis always covers the
full size range (0–8400 atoms) and the y-axes start from zero and end at a
rounded value (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten), so
figures of different runs line up as long as their maxima round to the same
value.

## Results

```
benchmarks/results/<machine>/<run id>/meta.json
benchmarks/results/<machine>/<run id>/<case>/<system>/<n_atoms>.json
```

The results directory is gitignored. The machine defaults to the hostname
(`--machine` overrides it). The run id is the first 12 characters of the commit
sha of the checkout that the *imported* `dscribe` comes from. `meta.json` holds
the commit, the package versions, the CPU and the sha256 of the compiled
extension.

Each measurement is written as soon as it finishes. Re-running a command skips
existing results, so an interrupted run resumes where it stopped. Use `--force`
to re-measure, and `--retry-failed` to retry errors and timeouts. A stored result
whose descriptor parameters or measurement method version (`METHOD_VERSION` in
`run.py`) differs from the current ones is not reused.

The run refuses to start if the compiled extension is older than the C++
sources. `uv run` does not rebuild it automatically.

## Benchmarking another checkout

`--python /path/to/other/.venv/bin/python` benchmarks the `dscribe` installed in
another environment, e.g. an editable install in a `git worktree` of an older
commit. The run is identified by that checkout's commit.

## Notes

- Timings on laptops are affected by CPU frequency scaling and other load.
  Compare runs made under similar conditions, and treat differences below
  ~10 % for very fast calls (< 10 ms) with care.
- The case parameters are in `cases.py`. Changing them makes stored results of
  that case incomparable: the run then refuses to reuse them. Consider adding a
  new case instead.
