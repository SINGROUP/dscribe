"""Plots the persisted benchmark results with matplotlib.

Plots are part of the results of a run: each run gets its own figures, stored
under ``<results>/<machine>/<run id>/plots/``. Runs are compared by looking at
their figures side by side. To make this easy, the axis ranges do not depend on
anything else than the data: the x-axis always covers the full size range, and
the y-axes start from zero and end at a rounded value (one of NICE_STEPS times
a power of ten).
"""

import math
import socket
from pathlib import Path

from benchmarks.cases import CASES, select_cases
from benchmarks.storage import Run, find_runs, list_machines, load_runs
from benchmarks.systems import DEFAULT_REPEATS, n_atoms_for

# Colors (from a validated categorical palette) and markers identify the system.
SYSTEM_STYLES = {
    "finite": {"color": "#257de0", "marker": "o"},
    "periodic": {"color": "#f47230", "marker": "s"},
}
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
# Fixed x-range covering all default sizes.
X_LIMITS = (0, n_atoms_for(max(DEFAULT_REPEATS)) * 1.05)
DEFAULT_FORMATS = ("png", "pdf")


def plots_dir(run: Run) -> Path:
    return run.path / "plots"


def _series(run, case: str, system: str, key):
    recs = run.records.get((case, system), {})
    pts = [(n, key(r)) for n, r in sorted(recs.items()) if r["status"] == "ok"]
    return [p[0] for p in pts], [p[1] for p in pts]


def _time(rec):
    return rec["timings"]["create_best"]


def _mem(rec):
    return rec["memory"]["peak_rss_delta"] / 2**20


def _output_mib(rec):
    return rec["output"]["nbytes"] / 2**20


def _style_axis(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


NICE_STEPS = (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)


def _nice_ceiling(value: float) -> float:
    """Smallest value of the form NICE_STEPS times a power of ten that is >= value."""
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    for step in NICE_STEPS:
        limit = step * 10**exponent
        if limit >= value * (1 - 1e-9):
            return limit
    return 10 ** (exponent + 1)


REFERENCE_STYLES = {1: (0, (4, 3)), 2: (0, (6, 2, 1, 2))}


def _reference_curves(ax, x_ref, y_ref):
    """Faint O(N) and O(N^2) curves from the origin through (x_ref, y_ref)."""
    if x_ref <= 0 or y_ref <= 0:
        return
    xs = [X_LIMITS[1] * i / 200 for i in range(201)]
    for power, ls in REFERENCE_STYLES.items():
        ys = [y_ref * (x / x_ref) ** power for x in xs]
        ax.plot(xs, ys, color="#b0b0b0", linewidth=1, linestyle=ls, zorder=1)


def _title(case, run: Run) -> str:
    commit = run.meta["commit"]
    sha = commit["sha"][:8] + ("-dirty" if commit["dirty"] else "")
    label = f" [{run.meta['label']}]" if run.meta.get("label") else ""
    return (
        f"{case.name} ({case.cls})\n"
        f"{sha}{label}  {commit['date'][:10]}  {commit['subject'][:60]}\n"
        f"{run.meta['machine']}: {run.meta['cpu']}"
    )


def plot_case(case, run: Run, formats, show: bool) -> list[Path]:
    """Plots one case of one run. Returns the written files (none if no data)."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    systems = [s for s in case.systems if _series(run, case.name, s, _time)[0]]
    if not systems:
        return []

    rows = [
        ("create() wall time [s]", _time),
        ("peak RSS increase [MiB]", _mem),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.5, 8.2), sharex=True)
    show_output = False
    for ax, (ylabel, key) in zip(axes, rows):
        _style_axis(ax)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(*X_LIMITS)

        all_y, ref = [], None
        for system in systems:
            x, y = _series(run, case.name, system, key)
            if not x:
                continue
            style = SYSTEM_STYLES[system]
            ax.plot(
                x,
                y,
                color=style["color"],
                marker=style["marker"],
                markersize=5,
                linewidth=2,
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=3,
            )
            all_y += y
            # The reference curves go through the point with the most atoms.
            if ref is None or x[-1] > ref[0]:
                ref = (x[-1], y[-1])
        if not all_y:
            continue
        ax.set_ylim(0, _nice_ceiling(max(all_y)))

        if key is _mem:
            # Size of the returned array, to tell output memory apart from
            # working memory. The axis range stays the one set by the data.
            for system in systems:
                x, y = _series(run, case.name, system, _output_mib)
                if x:
                    show_output = True
                    ax.plot(
                        x,
                        y,
                        color=TEXT_SECONDARY,
                        linewidth=1,
                        linestyle=(0, (1, 2)),
                        zorder=2,
                    )
        ylim = ax.get_ylim()
        _reference_curves(ax, *ref)
        ax.set_ylim(ylim)
    axes[-1].set_xlabel("number of atoms", fontsize=9)

    handles = [
        Line2D(
            [],
            [],
            linewidth=2,
            markersize=5,
            markeredgecolor="white",
            label=system,
            **SYSTEM_STYLES[system],
        )
        for system in systems
    ]
    for power, ls in REFERENCE_STYLES.items():
        handles.append(
            Line2D(
                [],
                [],
                color="#b0b0b0",
                linewidth=1,
                linestyle=ls,
                label="O(N)" if power == 1 else "O(N²)",
            )
        )
    if show_output:
        handles.append(
            Line2D(
                [],
                [],
                color=TEXT_SECONDARY,
                linewidth=1,
                linestyle=(0, (1, 2)),
                label="output array size",
            )
        )
    fig.suptitle(_title(case, run), fontsize=9, x=0.01, ha="left", linespacing=1.5)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))

    out_dir = plots_dir(run)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{case.name}.{fmt}"
        fig.savefig(path, dpi=150)
        paths.append(path)
    if show:
        plt.show()
    plt.close(fig)
    return paths


def plot_run(run: Run, cases, formats=DEFAULT_FORMATS, show=False) -> list[Path]:
    """Plots the given cases of one run into the run's plots directory."""
    # matplotlib is imported lazily so that running benchmarks does not need it.
    import matplotlib  # noqa: PLC0415

    if not show:
        matplotlib.use("Agg")
    paths = []
    for case in cases:
        paths += plot_case(case, run, formats, show)
    return paths


def _select_runs(all_runs, tokens):
    if not tokens:
        return all_runs
    selected = []
    for token in tokens:
        matches = find_runs(all_runs, token)
        if not matches:
            raise SystemExit(f"No run matches '{token}'.")
        selected += [r for r in matches if r not in selected]
    selected.sort(key=lambda r: r.sort_key())
    return selected


def cmd_plot(args) -> None:
    machine = args.machine or socket.gethostname()
    machine_dir = Path(args.results_dir) / machine
    all_runs = load_runs(machine_dir)
    if not all_runs:
        known = ", ".join(list_machines(Path(args.results_dir))) or "none"
        raise SystemExit(
            f"No runs found in {machine_dir} (machines with results: {known}).\n"
            "Run the benchmark first, e.g.: "
            "uv run python -m benchmarks run -d soap --label baseline"
        )
    cases = select_cases(args.descriptor)
    formats = args.format or DEFAULT_FORMATS
    for run in _select_runs(all_runs, args.runs):
        paths = plot_run(run, cases, formats, args.show)
        if paths:
            print(f"{run.run_id}: {len(paths)} files in {plots_dir(run)}")


def cmd_list(args) -> None:
    print("Cases:")
    for case in CASES.values():
        print(
            f"  {case.name:16s} family={case.family:15s} systems={','.join(case.systems)}"
        )
    results_dir = Path(args.results_dir)
    machines = [args.machine] if args.machine else list_machines(results_dir)
    for machine in machines:
        runs = load_runs(results_dir / machine)
        if not runs:
            continue
        print(f"\nRuns on {machine}:")
        for run in runs:
            n_ok = sum(
                r["status"] == "ok"
                for recs in run.records.values()
                for r in recs.values()
            )
            n_all = sum(len(recs) for recs in run.records.values())
            print(
                f"  {run.run_id:30s} {run.short_label:40s} "
                f"{n_ok}/{n_all} ok  {run.meta['commit']['subject'][:50]}"
            )


def add_plot_arguments(parser) -> None:
    parser.add_argument(
        "-d", "--descriptor", nargs="+", help="Case or family names. Default: all."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        help="Run ids, commit sha prefixes or labels to (re)plot. Default: all runs.",
    )
    parser.add_argument(
        "--format", nargs="+", help="Figure formats (default: png pdf)."
    )
    parser.add_argument("--show", action="store_true", help="Open the figures.")
