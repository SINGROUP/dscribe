"""Command line interface: python -m benchmarks {run,plot,list} [options]"""

import argparse

from benchmarks.plot import add_plot_arguments, cmd_list, cmd_plot
from benchmarks.run import add_arguments, cmd_run
from benchmarks.storage import DEFAULT_RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks", description="dscribe scaling benchmark"
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Where results are stored (default: benchmarks/results).",
    )
    common.add_argument(
        "--machine", help="Machine name for grouping results (default: hostname)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", parents=[common], help="Run measurements.")
    add_arguments(p_run)
    p_run.set_defaults(func=cmd_run)

    p_plot = sub.add_parser("plot", parents=[common], help="Plot stored results.")
    add_plot_arguments(p_plot)
    p_plot.set_defaults(func=cmd_plot)

    p_list = sub.add_parser("list", parents=[common], help="List cases and runs.")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Completed measurements are saved.")


if __name__ == "__main__":
    main()
