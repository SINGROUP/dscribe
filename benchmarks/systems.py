"""Test systems for the scaling benchmark.

All systems are cubic supercells of the conventional rock-salt NaCl cell. Using
an exactly cubic cell for every size minimizes the surface-to-volume ratio and
thus the number of periodic images that fall within a cutoff radius, so the
periodic results reflect the cost per atom rather than the cell shape. The
finite systems contain exactly the same atoms with periodicity turned off (a
cubic cluster), which makes the finite and periodic results directly comparable.
"""

import numpy as np
from ase import Atoms

LATTICE_CONSTANT = 5.64  # Angstrom, NaCl
ATOMS_PER_CELL = 8
RATTLE_STDEV = 0.05  # Angstrom
RATTLE_SEED = 7
SPECIES = ["Na", "Cl"]
SYSTEM_TYPES = ("finite", "periodic")
DEFAULT_REPEATS = tuple(range(1, 11))  # n_atoms = 8 * n^3: 8 ... 8000


def n_atoms_for(n: int) -> int:
    """Number of atoms in the n x n x n supercell."""
    return ATOMS_PER_CELL * n**3


def repeat_for(n_atoms: int) -> int:
    """Inverse of n_atoms_for. Raises if n_atoms is not a valid size."""
    n = round((n_atoms / ATOMS_PER_CELL) ** (1 / 3))
    if n_atoms_for(n) != n_atoms:
        raise ValueError(f"{n_atoms} atoms does not correspond to a cubic supercell.")
    return n


def conventional_cell() -> Atoms:
    a = LATTICE_CONSTANT
    na = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    cl = [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]]
    return Atoms(
        symbols=["Na"] * 4 + ["Cl"] * 4,
        scaled_positions=na + cl,
        cell=[a, a, a],
        pbc=True,
    )


def build_system(n: int, system_type: str) -> Atoms:
    """Build the n x n x n NaCl supercell.

    Args:
        n: Number of repetitions of the conventional cell along each axis.
        system_type: "periodic" or "finite".
    """
    if system_type not in SYSTEM_TYPES:
        raise ValueError(f"Unknown system type '{system_type}'.")
    atoms = conventional_cell() * (n, n, n)
    # Deterministic small displacements so that distances are not degenerate.
    rng = np.random.default_rng(RATTLE_SEED)
    atoms.positions += rng.normal(scale=RATTLE_STDEV, size=atoms.positions.shape)
    if system_type == "periodic":
        atoms.wrap()
    else:
        atoms.pbc = False
    return atoms
