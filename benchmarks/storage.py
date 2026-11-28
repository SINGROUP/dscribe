"""Reading and writing of persisted benchmark results.

Layout::

    <results_dir>/<machine>/<run_id>/meta.json
    <results_dir>/<machine>/<run_id>/<case>/<system>/<n_atoms>.json
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def measurement_path(run_dir: Path, case: str, system: str, n_atoms: int) -> Path:
    return run_dir / case / system / f"{n_atoms}.json"


@dataclass
class Run:
    run_id: str
    path: Path
    meta: dict
    # (case, system) -> {n_atoms: record}
    records: dict = field(default_factory=dict)

    @property
    def short_label(self) -> str:
        label = self.meta.get("label")
        sha = self.meta["commit"]["sha"][:8]
        name = sha + ("-dirty" if self.meta["commit"]["dirty"] else "")
        date = self.meta["commit"]["date"][:10]
        return f"{name} {label} ({date})" if label else f"{name} ({date})"

    def matches(self, token: str) -> bool:
        return (
            self.run_id.startswith(token)
            or self.meta["commit"]["sha"].startswith(token)
            or self.meta.get("label") == token
        )

    def sort_key(self):
        return (self.meta["commit"]["date"], self.meta.get("created", ""))


def find_runs(runs: list[Run], token: str) -> list[Run]:
    """Runs matching a token. An exact run id or label wins over prefix matches."""
    exact = [r for r in runs if token in (r.run_id, r.meta.get("label"))]
    return exact or [r for r in runs if r.matches(token)]


def load_run(run_dir: Path) -> Run:
    run = Run(run_id=run_dir.name, path=run_dir, meta=read_json(run_dir / "meta.json"))
    for rec_path in run_dir.glob("*/*/*.json"):
        rec = read_json(rec_path)
        run.records.setdefault((rec["case"], rec["system"]), {})[rec["n_atoms"]] = rec
    return run


def load_runs(machine_dir: Path) -> list[Run]:
    if not machine_dir.is_dir():
        return []
    runs = [load_run(p.parent) for p in sorted(machine_dir.glob("*/meta.json"))]
    runs.sort(key=Run.sort_key)
    return runs


def list_machines(results_dir: Path) -> list[str]:
    if not results_dir.is_dir():
        return []
    return sorted(p.name for p in results_dir.iterdir() if p.is_dir())
