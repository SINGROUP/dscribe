"""Registry of descriptor benchmark cases.

Each case has one fixed, representative parameter set. The parameters are
stored with every measurement so that results from different parameter sets
are never silently mixed. If you change the parameters of an existing case,
consider renaming the case instead, since old results are then no longer
comparable.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from benchmarks.systems import SPECIES


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    cls: str
    # Builds the constructor kwargs from (periodic, n_atoms).
    params: Callable[[bool, int], dict[str, Any]]
    systems: tuple[str, ...] = ("finite", "periodic")
    # Whether the constructor takes the "periodic" argument.
    takes_periodic: bool = True
    create_kwargs: dict[str, Any] = field(default_factory=dict)

    def init_kwargs(self, system_type: str, n_atoms: int) -> dict[str, Any]:
        periodic = system_type == "periodic"
        kwargs = dict(self.params(periodic, n_atoms))
        if self.takes_periodic:
            kwargs["periodic"] = periodic
        return kwargs

    def build(self, system_type: str, n_atoms: int):
        # Imported lazily: only the worker process may import dscribe.
        import dscribe.descriptors  # noqa: PLC0415

        cls = getattr(dscribe.descriptors, self.cls)
        return cls(**self.init_kwargs(system_type, n_atoms))


def _const(**kwargs) -> Callable[[bool, int], dict[str, Any]]:
    return lambda periodic, n_atoms: kwargs


def _matrix(**kwargs) -> Callable[[bool, int], dict[str, Any]]:
    return lambda periodic, n_atoms: {"n_atoms_max": n_atoms, **kwargs}


_K2_WEIGHTING = {"function": "exp", "scale": 0.5, "threshold": 1e-3}
_K3_WEIGHTING = {"function": "exp", "scale": 0.5, "threshold": 1e-3}

_MBTR_K1 = {
    "geometry": {"function": "atomic_number"},
    "grid": {"min": 0, "max": 20, "sigma": 0.1, "n": 100},
    "weighting": {"function": "unity"},
}
_MBTR_K2 = {
    "geometry": {"function": "inverse_distance"},
    "grid": {"min": 0, "max": 1.0, "sigma": 0.02, "n": 100},
    "weighting": _K2_WEIGHTING,
}
_MBTR_K3 = {
    "geometry": {"function": "cosine"},
    "grid": {"min": -1, "max": 1, "sigma": 0.02, "n": 100},
    "weighting": _K3_WEIGHTING,
}
_LMBTR_K2 = {
    "geometry": {"function": "distance"},
    "grid": {"min": 0, "max": 10, "sigma": 0.1, "n": 100},
    "weighting": _K2_WEIGHTING,
}
_LMBTR_K3 = {
    "geometry": {"function": "cosine"},
    "grid": {"min": -1, "max": 1, "sigma": 0.02, "n": 100},
    "weighting": _K3_WEIGHTING,
}

_CASE_LIST = [
    Case(
        name="soap",
        family="soap",
        cls="SOAP",
        params=_const(
            species=SPECIES, r_cut=5.0, n_max=8, l_max=6, sigma=0.5, rbf="gto"
        ),
    ),
    Case(
        name="acsf",
        family="acsf",
        cls="ACSF",
        params=_const(
            species=SPECIES,
            r_cut=6.0,
            g2_params=[[1.0, 0.0], [0.1, 0.0], [0.01, 0.0], [0.1, 2.0]],
            g4_params=[
                [0.001, 1.0, -1.0],
                [0.001, 1.0, 1.0],
                [0.001, 2.0, -1.0],
                [0.001, 2.0, 1.0],
            ],
        ),
    ),
    Case(
        name="lmbtr_k2",
        family="lmbtr",
        cls="LMBTR",
        params=_const(species=SPECIES, **_LMBTR_K2),
    ),
    Case(
        name="lmbtr_k3",
        family="lmbtr",
        cls="LMBTR",
        params=_const(species=SPECIES, **_LMBTR_K3),
    ),
    Case(
        name="mbtr_k1",
        family="mbtr",
        cls="MBTR",
        params=_const(species=SPECIES, **_MBTR_K1),
    ),
    Case(
        name="mbtr_k2",
        family="mbtr",
        cls="MBTR",
        params=_const(species=SPECIES, **_MBTR_K2),
    ),
    Case(
        name="mbtr_k3",
        family="mbtr",
        cls="MBTR",
        params=_const(species=SPECIES, **_MBTR_K3),
    ),
    Case(
        name="valleoganov_k2",
        family="valleoganov",
        cls="ValleOganov",
        params=_const(
            species=SPECIES, function="distance", n=100, sigma=0.05, r_cut=6.0
        ),
        systems=("periodic",),
        takes_periodic=False,
    ),
    Case(
        name="valleoganov_k3",
        family="valleoganov",
        cls="ValleOganov",
        params=_const(species=SPECIES, function="angle", n=100, sigma=0.5, r_cut=6.0),
        systems=("periodic",),
        takes_periodic=False,
    ),
    Case(
        name="coulombmatrix",
        family="coulombmatrix",
        cls="CoulombMatrix",
        params=_matrix(permutation="sorted_l2"),
        systems=("finite",),
        takes_periodic=False,
    ),
    Case(
        name="sinematrix",
        family="sinematrix",
        cls="SineMatrix",
        params=_matrix(permutation="sorted_l2"),
        systems=("periodic",),
        takes_periodic=False,
    ),
    Case(
        name="ewaldsummatrix",
        family="ewaldsummatrix",
        cls="EwaldSumMatrix",
        params=_matrix(permutation="sorted_l2"),
        systems=("periodic",),
        takes_periodic=False,
    ),
]

CASES: dict[str, Case] = {c.name: c for c in _CASE_LIST}
FAMILIES: dict[str, list[str]] = {}
for _c in _CASE_LIST:
    FAMILIES.setdefault(_c.family, []).append(_c.name)


def select_cases(names: list[str] | None) -> list[Case]:
    """Resolve case or family names into a list of cases (registry order)."""
    if not names:
        return list(CASES.values())
    selected = set()
    for name in names:
        name = name.lower()
        if name in CASES:
            selected.add(name)
        elif name in FAMILIES:
            selected.update(FAMILIES[name])
        else:
            valid = ", ".join(sorted(set(CASES) | set(FAMILIES)))
            raise SystemExit(f"Unknown descriptor '{name}'. Valid names: {valid}")
    return [c for c in CASES.values() if c.name in selected]
