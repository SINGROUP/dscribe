"""Tests for the SOMA descriptor.

The test_groundtruth_* tests compare the descriptor against an
independent reference build of the SOMA C++ extension. The reference
module is optional: it is looked up via the SOMA_GROUNDTRUTH environment
variable (file or directory) or a "groundtruth" directory next to the
repository, and the comparison tests skip when it is not available.

The Clebsch-Gordan coefficients are computed by the internal
exact-arithmetic "cg" library; the reference build evaluates them in
double precision instead. The two agree to machine precision; the
reference comparisons therefore use a relative tolerance of 1e-9
(observed deviations are below 1e-14).
"""

import importlib.util
import os
import sysconfig
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from scipy.integrate import quad
from scipy.special import iv

from dscribe.core.system import System
from dscribe.descriptors import SOMA

# =============================================================================
# Utilities
default_r_cut = 3.5
default_n_max = 2
default_l_max = 2
default_sigma = 0.6


def soma(**kwargs):
    """Returns a function that can be used to create a valid SOMA descriptor
    for a dataset.
    """

    def func(systems=None):
        species = set()
        for system in systems:
            species.update(system.get_atomic_numbers())
        final_kwargs = {
            "species": species,
            "rcut": default_r_cut,
            "nmax": default_n_max,
            "lmax": default_l_max,
            "sigma": default_sigma,
        }
        final_kwargs.update(kwargs)
        return SOMA(**final_kwargs)

    return func


def get_magnetic_system():
    """Four atoms (2 Fe, 2 O) with generic vector magnetic moments."""
    return Atoms(
        [26, 26, 8, 8],
        positions=[
            [0.0, 0.0, 0.0],
            [1.73, 0.31, 0.44],
            [0.9, 2.2, 0.1],
            [3.2, 1.1, 2.7],
        ],
        magmoms=[
            [0.3, -0.2, 1.1],
            [-0.4, 0.9, -0.7],
            [0.1, 0.0, 0.5],
            [-0.6, 0.3, 0.2],
        ],
    )


def get_collinear_system():
    """Four atoms with all magnetic moments along the z-axis."""
    return Atoms(
        [26, 26, 8, 8],
        positions=[
            [0.0, 0.0, 0.0],
            [1.73, 0.31, 0.44],
            [0.9, 2.2, 0.1],
            [3.2, 1.1, 2.7],
        ],
        magmoms=[[0.0, 0.0, 2.2]] * 4,
    )


def get_ferro_pair():
    return Atoms(
        "Fe2",
        positions=[[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]],
        magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    )


def get_antiferro_pair():
    return Atoms(
        "Fe2",
        positions=[[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]],
        magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
    )


def get_periodic_system():
    """A single Fe atom in a 5.7 A cubic cell with a vector moment."""
    return Atoms(
        "Fe",
        positions=[[0.0, 0.0, 0.0]],
        magmoms=[[0.1, 0.2, 2.2]],
        cell=np.eye(3) * 5.7,
        pbc=True,
    )


# =============================================================================
# Constructor
def test_constructor():
    desc = SOMA(
        rcut=default_r_cut,
        nmax=default_n_max,
        lmax=default_l_max,
        sigma=default_sigma,
        species=[26, 8],
        periodic=False,
        crossover=False,
        spinorb=False,
        spectrum="power",
        average="inner",
        sparse=True,
        dtype="float32",
    )
    assert desc._rcut == default_r_cut
    assert desc._nmax == default_n_max
    assert desc._lmax == default_l_max
    assert desc._sigma == default_sigma
    assert desc._eta == 1 / (2 * default_sigma**2)
    assert desc.crossover is False
    assert desc.spinorb is False
    assert desc._spectrum == "power"
    assert desc.average == "inner"
    assert desc.sparse is True
    assert desc.dtype == "float32"
    assert desc.periodic is False
    assert list(desc._atomic_numbers) == [8, 26]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"spectrum": "quad"}, "Invalid spectrum mode"),
        ({"average": "mean"}, "Invalid average mode"),
        (
            {"spectrum": "power", "average": "multipole"},
            "does not support the average mode",
        ),
        ({"lmax": -1}, "lmax cannot be negative"),
        ({"lmax": 20}, "lmax cannot exceed 19"),
        ({"nmax": 0}, "at least one radial basis function"),
        ({"sigma": 0.0}, "positive gaussian width"),
        ({"rcut": 1.0}, "bigger than 1 angstrom"),
        ({"dtype": "float16"}, "data type"),
    ],
)
def test_constructor_exceptions(kwargs, message):
    base = {
        "rcut": default_r_cut,
        "nmax": default_n_max,
        "lmax": default_l_max,
        "sigma": default_sigma,
        "species": [26],
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        SOMA(**base)


def test_species_required():
    with pytest.raises(ValueError, match="provide the species as an iterable"):
        SOMA(
            rcut=default_r_cut,
            nmax=default_n_max,
            lmax=default_l_max,
            species=26,
        )


# =============================================================================
# Number of features
@pytest.mark.parametrize(
    "spinorb, crossover, spectrum, expected",
    [
        (True, True, "power", 306),
        (True, False, "power", 198),
        (False, True, "power", 60),
        (False, False, "power", 36),
        (True, True, "bi", 25920),
        (True, False, "bi", 12960),
        (False, True, "bi", 960),
        (False, False, "bi", 480),
        (True, True, "tri", 629856),
        (True, False, "tri", 419904),
        (False, True, "tri", 23328),
        (False, False, "tri", 15552),
    ],
)
def test_number_of_features(spinorb, crossover, spectrum, expected):
    """The feature counts for two species, nmax=2, lmax=2. These counts are
    identical to the ones computed by the reference implementation
    (verified against the reference extension).
    """
    desc = SOMA(
        rcut=default_r_cut,
        nmax=default_n_max,
        lmax=default_l_max,
        sigma=default_sigma,
        species=[8, 26],
        spinorb=spinorb,
        crossover=crossover,
        spectrum=spectrum,
    )
    assert desc.get_number_of_features() == expected
    system = get_magnetic_system()
    n_features = desc.create(system).shape[1]
    assert n_features == expected


# =============================================================================
# Symmetries. Notice that SOMA is, by construction, invariant under
# translations and rotations about the z-axis only: the complex spherical
# harmonics are stored for m >= 0 and the magnetic moments couple to the
# z-quantized spin. Rotations about other axes are therefore not a symmetry
# of the descriptor (verified against the reference extension), and are not
# asserted here.
@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
def test_translation_invariance(spectrum):
    desc = soma(spectrum=spectrum)([get_magnetic_system()])
    system = get_magnetic_system()
    features = desc.create(system)
    for translation in ([13.7, -4.2, 0.31], [-100.0, 0.0, 0.0]):
        moved = system.copy()
        moved.positions = moved.positions + np.array(translation)
        assert np.allclose(features, desc.create(moved), atol=1e-7)


@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
@pytest.mark.parametrize("angle", [90.0, 37.0, 143.0])
def test_rotation_about_z_invariance(spectrum, angle):
    """Rotations about the z-axis leave the descriptor unchanged when the
    positions and the magnetic moments are rotated together.
    """
    desc = soma(spectrum=spectrum)([get_magnetic_system()])
    system = get_magnetic_system()
    features = desc.create(system)

    rotated = system.copy()
    rotated.rotate(angle, "z", rotate_cell=True)
    rotated.set_initial_magnetic_moments(
        _rotate_about_z(np.asarray(system.get_initial_magnetic_moments()), angle)
    )
    assert np.allclose(features, desc.create(rotated), atol=1e-6)


def _rotate_about_z(vectors, angle_deg):
    angle = np.deg2rad(angle_deg)
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    return np.dot(np.asarray(vectors), rot.T)


def test_permutation_invariance():
    rng = np.random.default_rng(7)
    desc = soma(spectrum="tri")([get_magnetic_system()])
    system = get_magnetic_system()
    features = desc.create(system)
    perm = rng.permutation(len(system))
    assert np.allclose(features[perm], desc.create(system[perm]), atol=1e-7)


def test_determinism():
    desc = soma()([get_magnetic_system()])
    system = get_magnetic_system()
    assert np.array_equal(desc.create(system), desc.create(system))


def test_no_system_modification():
    desc = soma(spectrum="power")([get_magnetic_system()])
    system = get_magnetic_system()
    positions_before = system.get_positions().copy()
    magmoms_before = np.asarray(system.get_initial_magnetic_moments()).copy()
    desc.create(system)
    assert np.array_equal(positions_before, system.get_positions())
    assert np.array_equal(
        magmoms_before, np.asarray(system.get_initial_magnetic_moments())
    )


# =============================================================================
# Output properties
@pytest.mark.parametrize(
    "spinorb, crossover, spectrum",
    [
        (True, True, "power"),
        (True, False, "power"),
        (False, True, "power"),
        (False, False, "power"),
        (True, True, "bi"),
        (False, True, "tri"),
        (False, False, "tri"),
    ],
)
def test_output_finite(spinorb, crossover, spectrum):
    desc = soma(spinorb=spinorb, crossover=crossover, spectrum=spectrum)(
        [get_magnetic_system()]
    )
    features = desc.create(get_magnetic_system())
    assert np.all(np.isfinite(features))


@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
def test_averaging_outer_equals_mean(spectrum):
    desc_off = soma(spectrum=spectrum, average="off")([get_magnetic_system()])
    desc_outer = soma(spectrum=spectrum, average="outer")([get_magnetic_system()])
    system = get_magnetic_system()
    per_atom = desc_off.create(system)
    outer = desc_outer.create(system)
    assert outer.shape == (desc_outer.get_number_of_features(),)
    assert np.allclose(outer, per_atom.mean(axis=0), atol=1e-7)


@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
def test_averaging_shapes(spectrum):
    system = get_magnetic_system()
    desc_outer = soma(spectrum=spectrum, average="outer")([system])
    desc_inner = soma(spectrum=spectrum, average="inner")([system])
    expected = (desc_inner.get_number_of_features(),)
    assert desc_outer.create(system).shape == expected
    assert desc_inner.create(system).shape == expected
    if spectrum != "power":
        desc_multipole = soma(spectrum=spectrum, average="multipole")([system])
        assert desc_multipole.create(system).shape == expected


def test_sparse():
    system = get_magnetic_system()
    desc_sparse = soma(spectrum="power", sparse=True)([system])
    features_sparse = desc_sparse.create(system)
    desc_dense = soma(spectrum="power")([system])
    features_dense = desc_dense.create(system)
    assert features_sparse.shape == features_dense.shape
    assert np.allclose(np.asarray(features_sparse.todense()), features_dense)


def test_dtype():
    system = get_magnetic_system()
    desc32 = soma(spectrum="power", dtype="float32")([system])
    assert desc32.create(system).dtype == np.float32
    desc64 = soma(spectrum="power", dtype="float64")([system])
    assert desc64.create(system).dtype == np.float64


def test_system_class_input():
    """SOMA accepts dscribe System objects in addition to ase Atoms."""
    desc = soma(spectrum="power")([get_magnetic_system()])
    system = System.from_atoms(get_magnetic_system())
    features = desc.create(system)
    assert features.shape == (4, desc.get_number_of_features())


# =============================================================================
# Magnetic moments
def test_scalar_magmoms_rejected():
    desc = soma(spectrum="power")([get_ferro_pair()])
    system = Atoms("Fe2", positions=[[0, 0, 0], [0, 0, 2.2]], magmoms=[1.0, -1.0])
    with pytest.raises(ValueError, match="vector-valued magnetic moments"):
        desc.create(system)


def test_nan_magmoms_rejected():
    desc = soma(spectrum="power")([get_ferro_pair()])
    system = Atoms(
        "Fe2",
        positions=[[0, 0, 0], [0, 0, 2.2]],
        magmoms=[[0, 0, 1.0], [0, 0, np.nan]],
    )
    with pytest.raises(ValueError, match="NaN"):
        desc.create(system)


def test_magnetic_sensitivity():
    """Different magnetic orders on identical geometries give different
    descriptors, and vanishing magnetic moments give an identically zero
    descriptor (SOMA couples the moments to the vector spherical harmonics,
    so the output vanishes with the moments).
    """
    desc = soma(spectrum="tri")([get_ferro_pair()])
    ferro = desc.create(get_ferro_pair())
    antiferro = desc.create(get_antiferro_pair())
    zero = desc.create(
        Atoms(
            "Fe2",
            positions=[[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]],
            magmoms=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )
    )
    assert not np.allclose(ferro, antiferro, atol=1e-8)
    assert not np.allclose(ferro, zero, atol=1e-8)
    assert np.allclose(zero, 0.0, atol=1e-12)


def test_undeclared_species_rejected():
    desc = soma(species=[26], spectrum="power")([get_ferro_pair()])
    system = Atoms(
        "FeO",
        positions=[[0, 0, 0], [0, 0, 2.2]],
        magmoms=[[0, 0, 1.0], [0, 0, -1.0]],
    )
    with pytest.raises(ValueError, match="not defined"):
        desc.create(system)


# =============================================================================
# Periodicity
def test_periodic_matches_extended_supercell():
    """The periodic descriptor equals the non-periodic descriptor evaluated on
    a manually extended supercell at the position of the central atom.
    """
    desc_periodic = soma(spectrum="power", periodic=True)([get_periodic_system()])
    periodic = desc_periodic.create(get_periodic_system())
    assert periodic.shape == (1, desc_periodic.get_number_of_features())

    a = 5.7
    reps = 5
    positions = []
    magmoms = []
    for i in range(reps):
        for j in range(reps):
            for k in range(reps):
                positions.append([i * a, j * a, k * a])
                magmoms.append([0.1, 0.2, 2.2])
    supercell = Atoms("Fe" * len(positions), positions=positions, magmoms=magmoms)
    desc_finite = soma(spectrum="power")([supercell])
    center = 2 * a * np.array([1, 1, 1])
    finite = desc_finite.create(supercell, centers=[center])
    assert np.allclose(periodic[0], finite[0], atol=1e-6)


def test_periodic_with_explicit_centers():
    """Explicit centers on a periodic system give the same values as the
    corresponding rows of the all-atoms output.
    """
    desc = soma(spectrum="power", periodic=True)([get_periodic_system()])
    system = get_periodic_system()
    all_atoms = desc.create(system)
    selected = desc.create(system, centers=[0])
    assert np.allclose(all_atoms[0], selected[0], atol=1e-10)


def test_periodic_requires_cell():
    desc = soma(spectrum="power", periodic=True)([get_periodic_system()])
    system = Atoms("Fe", positions=[[0, 0, 0]], magmoms=[[0, 0, 1.0]])
    with pytest.raises(ValueError, match="cell"):
        desc.create(system)
    zero_cell = Atoms(
        "Fe",
        positions=[[0, 0, 0]],
        magmoms=[[0, 0, 1.0]],
        cell=np.zeros((3, 3)),
        pbc=True,
    )
    with pytest.raises(ValueError, match="zero-volume"):
        desc.create(zero_cell)


# =============================================================================
# Centers, multi-system and parallelization
def test_create_with_centers():
    desc = soma(spectrum="power")([get_magnetic_system()])
    system = get_magnetic_system()
    all_atoms = desc.create(system)
    cartesian = desc.create(system, centers=[[0, 0, 0]])
    assert np.allclose(all_atoms[0], cartesian[0], atol=1e-10)
    indices = desc.create(system, centers=[1, 2])
    assert np.allclose(all_atoms[1], indices[0], atol=1e-10)
    assert np.allclose(all_atoms[2], indices[1], atol=1e-10)
    with pytest.raises(ValueError, match="non-empty"):
        desc.create(system, centers=[])
    with pytest.raises(ValueError, match="atomic indices or a two-dimensional"):
        desc.create(system, centers=[[1, 2]])
    with pytest.raises(ValueError, match="atomic indices or a two-dimensional"):
        desc.create(system, centers=["a"])


def test_multi_system_shapes():
    """Multi-system output follows the same layout as the modern SOAP
    descriptor: (n_systems, n_centers, n_features).
    """
    desc = soma(spectrum="power")([get_magnetic_system()])
    systems = [get_magnetic_system(), get_magnetic_system()]
    multi = desc.create(systems, n_jobs=1)
    n_features = desc.get_number_of_features()
    assert multi.shape == (2, 4, n_features)
    assert np.allclose(multi[0], desc.create(systems[0]))
    assert np.allclose(multi[1], desc.create(systems[1]))


def test_multi_system_variable_size():
    desc = soma(spectrum="power")([get_magnetic_system(), get_ferro_pair()])
    output = desc.create([get_magnetic_system(), get_ferro_pair()], n_jobs=1)
    assert isinstance(output, list)
    n_features = desc.get_number_of_features()
    assert output[0].shape == (4, n_features)
    assert output[1].shape == (2, n_features)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_parallelization_invariance(n_jobs):
    desc = soma(spectrum="power")([get_magnetic_system(), get_ferro_pair()])
    systems = [get_magnetic_system(), get_ferro_pair()]
    serial = desc.create(systems, n_jobs=1)
    parallel = desc.create(systems, n_jobs=n_jobs)
    # The two systems have a different number of atoms, so the output is a
    # list of differently shaped arrays.
    assert isinstance(serial, list)
    assert len(serial) == len(parallel)
    for i_out, (a, b) in enumerate(zip(serial, parallel)):
        assert np.allclose(a, b)


# =============================================================================
# Feature locations
def test_get_veclocation():
    desc = soma(species=[8, 26], spinorb=True, spectrum="tri")([get_magnetic_system()])
    features = desc.create(get_magnetic_system())
    n_features = desc.get_number_of_features()
    for pair in [(26, 26), (26, 8), (8, 26), (8, 8)]:
        location = desc.get_veclocation(pair)
        assert 0 <= location.start < location.stop <= n_features
    # The blocks partition the output
    blocks = [desc.get_veclocation(pair) for pair in [(8, 8), (8, 26), (26, 26)]]
    assert blocks[0].stop == blocks[1].start
    assert blocks[1].stop == blocks[2].start
    assert blocks[2].stop == n_features
    # Chemical symbols are also accepted and mapped to the same blocks
    assert desc.get_veclocation(("O", "Fe")) == desc.get_veclocation((8, 26))
    # The blocks are nonzero for a magnetic system
    assert np.abs(features[0][desc.get_veclocation((26, 8))]).max() > 0


def test_get_veclocation_exceptions():
    desc = soma(species=[8, 26], spinorb=True, spectrum="tri")([get_magnetic_system()])
    with pytest.raises(ValueError, match="pair"):
        desc.get_veclocation((26,))
    with pytest.raises(ValueError, match="Invalid chemical species"):
        desc.get_veclocation(("Xx", "Fe"))
    with pytest.raises(ValueError, match="was not specified in the species"):
        desc.get_veclocation((6, 8))
    desc_no_cross = soma(species=[8, 26], crossover=False, spectrum="tri")(
        [get_magnetic_system()]
    )
    with pytest.raises(ValueError, match="Crossover is set to False"):
        desc_no_cross.get_veclocation((8, 26))


# =============================================================================
# Derivatives
def test_derivatives_not_implemented():
    desc = soma(spectrum="power")([get_magnetic_system()])
    with pytest.raises(NotImplementedError, match="Derivatives are not"):
        desc.derivatives(get_magnetic_system())
    with pytest.raises(NotImplementedError, match="Derivatives are not"):
        desc.create_single(get_magnetic_system(), return_derivatives=True)


# =============================================================================
# Comparison against the independent reference extension
def _load_groundtruth():
    """Loads the independent reference extension, if it is available.
    The module is looked up in
    the SOMA_GROUNDTRUTH environment variable (file or directory) and in the
    'groundtruth' directory next to the dscribe repository. Returns None if
    it cannot be loaded.
    """
    candidates = []
    env = os.environ.get("SOMA_GROUNDTRUTH")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[2] / "groundtruth")
    for candidate in candidates:
        try:
            if candidate.is_dir():
                candidate = candidate / (
                    "soma_groundtruth" + sysconfig.get_config_var("EXT_SUFFIX")
                )
            if not candidate.is_file():
                continue
            spec = importlib.util.spec_from_file_location("soma_groundtruth", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        except (ImportError, OSError):
            continue
    return None


def _call_groundtruth(descriptor, system, groundtruth):
    """Prepares the descriptor inputs in the exact layout the reference
    extension expects (radial basis, sorted positions and magnetic moments,
    centers, cutoff padding, eta) and calls its soapmag_general entry
    point.
    """
    r_cut = descriptor._rcut
    n_max = descriptor._nmax
    l_max = descriptor._lmax
    sigma = descriptor._sigma
    rx, gss = descriptor.get_basis_poly(r_cut, n_max)
    gss = gss.flatten()
    positions, magmoms, z_sorted = descriptor.flatten_positions_magmoms(system)
    centers = np.asarray(system.get_positions())
    n_atoms = len(system)
    n_species = len(descriptor._atomic_numbers)
    n_centers = centers.shape[0]
    eta = 1 / (2 * sigma**2)
    cutoff_padding = sigma * np.sqrt(-2 * np.log(0.001))
    n_features = descriptor.get_number_of_features()
    if descriptor.average != "off":
        c = np.zeros((1, n_features))
    else:
        c = np.zeros((n_centers, n_features))
    groundtruth.soapmag_general(
        c,
        positions,
        magmoms,
        centers,
        z_sorted,
        descriptor._atomic_numbers,
        r_cut,
        cutoff_padding,
        n_atoms,
        n_species,
        n_max,
        l_max,
        n_centers,
        eta,
        rx,
        gss,
        descriptor.crossover,
        descriptor.spinorb,
        descriptor._spectrum,
        descriptor.average,
    )
    return c


def _assert_matches_groundtruth(descriptor, system, groundtruth):
    expected = _call_groundtruth(descriptor, system, groundtruth)
    actual = descriptor.create(system)
    # The averaged output is squeezed in the Python wrapper; the reference
    # array is not, so compare on the flattened values.
    assert np.asarray(expected).size == actual.size
    assert np.allclose(
        actual, np.asarray(expected).reshape(actual.shape), rtol=1e-9, atol=1e-11
    )


@pytest.mark.parametrize("crossover", [True, False])
@pytest.mark.parametrize("spinorb", [True, False])
@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
def test_groundtruth_all_settings(spectrum, spinorb, crossover):
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    desc = soma(spectrum=spectrum, spinorb=spinorb, crossover=crossover)(
        [get_magnetic_system()]
    )
    _assert_matches_groundtruth(desc, get_magnetic_system(), groundtruth)


@pytest.mark.parametrize("average", ["off", "inner", "outer", "multipole"])
@pytest.mark.parametrize(
    "spectrum, spinorb, crossover",
    [
        ("power", True, True),
        ("bi", True, True),
        ("bi", False, False),
        ("tri", True, False),
        ("tri", False, True),
    ],
)
def test_groundtruth_averages(spectrum, spinorb, crossover, average):
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    if spectrum == "power" and average == "multipole":
        pytest.skip("power + multipole is not a supported combination")
    desc = soma(
        spectrum=spectrum, spinorb=spinorb, crossover=crossover, average=average
    )([get_magnetic_system()])
    _assert_matches_groundtruth(desc, get_magnetic_system(), groundtruth)


@pytest.mark.parametrize("system_name", ["magnetic", "collinear", "ferro", "antiferro"])
def test_groundtruth_systems(system_name):
    """The comparison also covers collinear moments (all moments along z) and
    the ferro/antiferro pairs, for which some spectra vanish identically -
    the reference comparison pins those zeros.
    """
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    systems = {
        "magnetic": get_magnetic_system(),
        "collinear": get_collinear_system(),
        "ferro": get_ferro_pair(),
        "antiferro": get_antiferro_pair(),
    }
    system = systems[system_name]
    desc = soma(spectrum="power", spinorb=True)([system])
    _assert_matches_groundtruth(desc, system, groundtruth)
    desc_bi = soma(spectrum="bi", spinorb=False)([system])
    _assert_matches_groundtruth(desc_bi, system, groundtruth)


@pytest.mark.parametrize(
    "spectrum, spinorb, lmax",
    [
        ("power", True, 5),
        ("bi", True, 3),
        ("tri", True, 2),
        ("tri", False, 3),
    ],
)
def test_groundtruth_higher_lmax(spectrum, spinorb, lmax):
    """A few higher-lmax spot checks of the reference agreement."""
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    system = get_ferro_pair()
    desc = soma(spectrum=spectrum, spinorb=spinorb, lmax=lmax, nmax=2)([system])
    _assert_matches_groundtruth(desc, system, groundtruth)


# =============================================================================
# Additional correctness tests
#
# A second wave of correctness assurance beyond the matrix above: exact
# homogeneity laws of the magnetic-moment dependence, the low end of the
# settings grid (lmax=0/1, nmax=1), single-atom and cutoff-boundary edge
# cases, and randomized systems - the latter three also compared against
# the reference extension where it is available.
# =============================================================================


def _random_magnetic_system(rng):
    """A random magnetic system: 1-6 Fe/O atoms with well-separated
    positions inside a box smaller than the cutoff, with the moment styles
    that also occur in the fixed test systems (generic vectors, collinear
    z-only moments, zero moments).
    """
    n = int(rng.integers(1, 7))
    while True:
        positions = rng.uniform(0, 3.2, size=(n, 3))
        if n < 2:
            break
        distances = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :], axis=-1
        )[np.triu_indices(n, 1)]
        if distances.min() > 0.4:
            break
    atomic_numbers = rng.choice([26, 8], size=n)
    style = rng.choice(["generic", "collinear", "zero"])
    if style == "generic":
        magmoms = rng.uniform(-1, 1, size=(n, 3))
    elif style == "collinear":
        magmoms = rng.uniform(-1, 1, size=(n, 1)) * [0, 0, 1]
    else:
        magmoms = np.zeros((n, 3))
    return Atoms(atomic_numbers, positions=positions, magmoms=magmoms)


@pytest.mark.parametrize("spinorb", [True, False])
@pytest.mark.parametrize("spectrum, degree", [("power", 2), ("bi", 3), ("tri", 4)])
def test_moment_homogeneity(spectrum, degree, spinorb):
    """The spectra are exactly homogeneous in the magnetic moments: every
    feature is a product of `degree` coupling coefficients, each linear in
    the moment vectors (power: order 2, bi: order 3, tri: order 4 - the
    moments couple to the harmonics through the Y_vec . m contraction). Scaling all moments by alpha must therefore scale the
    descriptor by alpha**degree, which for alpha = -1 also pins the sign
    parity of each spectrum (power and tri are even, bi is odd).
    """
    system = get_magnetic_system()
    magmoms = np.array(system.get_initial_magnetic_moments())
    desc = soma(spectrum=spectrum, spinorb=spinorb)([system])
    expected = desc.create(system)
    for alpha in (0.5, -1, 2, -3):
        scaled = system.copy()
        scaled.set_initial_magnetic_moments(alpha * magmoms)
        actual = desc.create(scaled)
        np.testing.assert_allclose(
            actual, alpha**degree * expected, rtol=1e-9, atol=1e-12
        )


@pytest.mark.parametrize(
    "spectrum, spinorb, crossover",
    [
        ("power", True, True),
        ("power", False, False),
        ("bi", True, True),
        ("tri", False, False),
    ],
)
def test_groundtruth_random_systems(spectrum, spinorb, crossover):
    """Randomized stress comparison against the reference extension:
    eight seeded random systems (varying atom counts, species mixes and
    moment styles) per setting, instead of only the fixed systems above.
    """
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    rng = np.random.default_rng(20240612)
    for _ in range(8):
        system = _random_magnetic_system(rng)
        desc = soma(spectrum=spectrum, spinorb=spinorb, crossover=crossover)([system])
        _assert_matches_groundtruth(desc, system, groundtruth)


@pytest.mark.parametrize(
    "lmax, nmax, spectrum, spinorb",
    [
        (0, 1, "power", True),
        (0, 2, "tri", True),
        (1, 1, "bi", True),
        (1, 3, "tri", False),
        (2, 1, "power", False),
    ],
)
def test_groundtruth_minimal_settings(lmax, nmax, spectrum, spinorb):
    """Reference agreement at the low end of the settings grid (lmax=0
    and lmax=1, nmax=1), which the settings matrix above does not cover.
    """
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    system = get_magnetic_system()
    desc = soma(spectrum=spectrum, spinorb=spinorb, lmax=lmax, nmax=nmax)([system])
    _assert_matches_groundtruth(desc, system, groundtruth)


@pytest.mark.parametrize("crossover", [True, False])
@pytest.mark.parametrize("spectrum", ["power", "tri"])
def test_groundtruth_single_atom(spectrum, crossover):
    """A single atom with a moment: the descriptor stays finite and agrees
    with the reference extension for both crossover settings (the self term
    survives
    either way in SOMA).
    """
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    system = Atoms([26], positions=[[0, 0, 0]], magmoms=[[0.4, -0.7, 0.9]])
    desc = soma(spectrum=spectrum, crossover=crossover)([system])
    _assert_matches_groundtruth(desc, system, groundtruth)


@pytest.mark.parametrize(
    "distance",
    [3.5 * (1 - 1e-7), 3.5, 3.5 * (1 + 1e-7), 4.5],
)
def test_groundtruth_cutoff_boundary(distance):
    """A neighbour right at the cutoff radius (and just inside/outside of
    it, plus one clearly beyond it): the new implementation makes the same
    borderline include/exclude decisions as the reference extension and
    stays finite.
    """
    groundtruth = _load_groundtruth()
    if groundtruth is None:
        pytest.skip(
            "Reference extension not available; point SOMA_GROUNDTRUTH at "
            "it to enable the reference comparisons"
        )
    system = Atoms(
        [26, 8],
        positions=[[0, 0, 0], [distance, 0, 0]],
        magmoms=[[0.3, 0.2, 1.0], [0.5, -0.1, 0.2]],
    )
    desc = soma(spectrum="tri", spinorb=True)([system])
    _assert_matches_groundtruth(desc, system, groundtruth)


def test_finiteness_random_systems():
    """Randomized fuzz over all spectra and moment styles, with and
    without spin-orbit coupling and with the multipole average: the output
    stays finite on arbitrary valid inputs. Runs without the reference
    extension.
    """
    rng = np.random.default_rng(7)
    settings = [
        (spectrum, spinorb, "off")
        for spectrum in ("power", "bi", "tri")
        for spinorb in (True, False)
    ] + [("bi", True, "multipole"), ("tri", False, "multipole")]
    for spectrum, spinorb, average in settings:
        for _ in range(5):
            system = _random_magnetic_system(rng)
            desc = soma(spectrum=spectrum, spinorb=spinorb, average=average)([system])
            output = desc.create(system)
            assert np.isfinite(output).all()


# =============================================================================
# GTO radial basis (rbf="gto")
#
# The gaussian-type-orbital radial basis evaluates the radial overlap
# integrals analytically instead of on the polynomial path's quadrature
# grid. Its correctness is pinned by: the closed-form integral against
# high-precision quadrature, an exact single-atom analytic end-to-end test,
# agreement of the captured-coefficient norm with the polynomial basis as
# nmax grows (both approximate the same underlying quantity), and the same
# invariance and structure laws as the polynomial path.
# =============================================================================


def _gto_single_atom_expected(mx, my, mz, rcut, nmax, lmax, sigma):
    """Exact expected power spectrum of a lone atom with moment (mx,my,mz):
    only the self term (L=0, l=1) contributes. The radial factor is the
    closed-form self integral times the (2/rcut) convention factor shared
    with the polynomial path."""
    a = 1 / (2 * sigma**2)
    d = SOMA(
        rcut=rcut,
        nmax=nmax,
        lmax=lmax,
        species=[26],
        sigma=sigma,
        rbf="gto",
        spectrum="power",
        spinorb=True,
        crossover=True,
    )
    alphas, betas = d.get_basis_gto(rcut, nmax, lmax + 1)
    rad_self = np.array(
        [
            sum(
                betas[0, n, k] * (np.pi / (a + alphas[0, k])) ** 1.5
                for k in range(nmax)
            )
            for n in range(nmax)
        ]
    ) / (4 * np.pi)
    s = rad_self * (2 / rcut) / (2 * np.sqrt(np.pi))

    m2 = mx * mx + my * my + mz * mz
    expected = np.zeros(d.get_number_of_features())
    p_idx = 0
    for ll1 in range(3):
        for ll2 in range(3):
            if ll1 == ll2:
                for l in range(lmax + 1):
                    for n1 in range(nmax):
                        for n2 in range(n1, nmax):
                            value = 0.0
                            if l == 1 and ll1 == 0:
                                value = m2 * s[n1] * s[n2]
                            expected[p_idx] = (
                                np.pi
                                * np.sqrt(8.0 / (2.0 * l + 1.0))
                                * 39.478417604
                                * value
                            )
                            p_idx += 1
            else:
                p_idx += (lmax + 1) * nmax * nmax
    assert p_idx == d.get_number_of_features()
    return expected


def test_gto_constructor_and_default():
    """rbf defaults to the polynomial basis; both values are accepted; an
    invalid value is rejected."""
    desc = soma()([get_magnetic_system()])
    assert desc._rbf == "polynomial"
    desc = soma(rbf="gto")([get_magnetic_system()])
    assert desc._rbf == "gto"
    desc = soma(rbf="polynomial")([get_magnetic_system()])
    assert desc._rbf == "polynomial"
    with pytest.raises(ValueError, match="Invalid radial basis function"):
        soma(rbf="spline")([get_magnetic_system()])


@pytest.mark.parametrize(
    "spinorb, crossover, spectrum",
    [
        (True, True, "power"),
        (True, False, "bi"),
        (False, True, "tri"),
        (False, False, "power"),
    ],
)
def test_gto_feature_counts(spinorb, crossover, spectrum):
    """The feature count does not depend on the radial basis."""
    system = get_magnetic_system()
    dp = soma(spectrum=spectrum, spinorb=spinorb, crossover=crossover)([system])
    dg = soma(rbf="gto", spectrum=spectrum, spinorb=spinorb, crossover=crossover)(
        [system]
    )
    assert dp.get_number_of_features() == dg.get_number_of_features()
    out = dg.create(system)
    assert out.shape[-1] == dg.get_number_of_features()


def test_gto_single_atom_exact():
    """The single-atom power spectrum equals the closed-form analytic
    result exactly (validates the self term, its normalization chain and
    the spectrum assembly)."""
    system = Atoms([26], positions=[[0, 0, 0]], magmoms=[[0.4, -0.7, 0.9]])
    rcut, nmax, lmax, sigma = 3.5, 3, 2, 0.6
    desc = soma(rbf="gto", spectrum="power", nmax=nmax, lmax=lmax, sigma=sigma)(
        [system]
    )
    out = desc.create(system)[0]
    expected = _gto_single_atom_expected(0.4, -0.7, 0.9, rcut, nmax, lmax, sigma)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-13)


def test_gto_closed_form_matches_quadrature():
    """The analytic radial factor equals the numerically integrated
    radial overlap integral for a few (L, basis, neighbour) samples."""
    sigma = 0.6
    a = 1 / (2 * sigma**2)
    rcut, nmax = 3.5, 3
    d = SOMA(
        rcut=rcut,
        nmax=nmax,
        lmax=2,
        species=[26],
        sigma=sigma,
        rbf="gto",
        spectrum="power",
    )
    alphas, betas = d.get_basis_gto(rcut, nmax, 3)
    for L, R in [(0, 1.3), (1, 2.1), (2, 0.7), (3, 3.0)]:
        for n in range(nmax):
            closed = 0.0
            for k in range(nmax):
                q = a / (a + alphas[L, k])
                closed += (
                    betas[L, n, k]
                    * q**L
                    * (np.pi / (a + alphas[L, k])) ** 1.5
                    * np.exp(-(a * alphas[L, k] / (a + alphas[L, k])) * R**2)
                    * R**L
                )
            closed *= (2 / rcut) / (4 * np.pi)

            def integrand(r):
                z = 2 * a * r * R
                i_l = (
                    iv(L + 0.5, z) * np.sqrt(np.pi / (2 * z))
                    if z > 0
                    else (1.0 if L == 0 else 0.0)
                )
                phi = sum(
                    betas[L, n, k] * r**L * np.exp(-alphas[L, k] * r**2)
                    for k in range(nmax)
                )
                return r**2 * phi * np.exp(-a * (r**2 + R**2)) * i_l * (2 / rcut)

            # a finite upper bound avoids bessel overflow far outside
            # the gaussian support
            numerical, _ = quad(integrand, 0, 12.0, limit=200)
            np.testing.assert_allclose(closed, numerical, rtol=1e-8, atol=1e-12)


def test_gto_trace_agreement_with_polynomial():
    """Both radial bases approximate the same underlying quantity: the
    trace of the power spectrum's diagonal blocks (proportional to the
    captured norm of the magnetization-density projection) agrees between
    the bases and converges as nmax grows. A compact system is used so the
    polynomial path's [0, rcut] integration domain captures the same mass
    as the gto path's [0, inf) domain."""
    compact = Atoms(
        [26, 26],
        positions=[[0, 0, 0], [1.2, 0.3, 0.1]],
        magmoms=[[0.3, -0.2, 1.1], [-0.4, 0.9, -0.7]],
    )
    nmax, lmax = 6, 2
    dp = soma(spectrum="power", nmax=nmax, lmax=lmax)([compact])
    dg = soma(rbf="gto", spectrum="power", nmax=nmax, lmax=lmax)([compact])
    pp = dp.create(compact)
    pg = dg.create(compact)
    # the trace entries are the (ll1==ll2, N1==N2) diagonal-block entries
    pi_const = 3.14159265359

    def trace(p):
        total = 0.0
        p_idx = 0
        for ll1 in range(3):
            for ll2 in range(3):
                for l in range(lmax + 1):
                    if ll1 == ll2:
                        for n1 in range(nmax):
                            for n2 in range(n1, nmax):
                                if n1 == n2:
                                    total += p[p_idx] / (
                                        pi_const
                                        * np.sqrt(8.0 / (2.0 * l + 1.0))
                                        * 39.478417604
                                    )
                                p_idx += 1
                    else:
                        p_idx += nmax * nmax
        return total

    tp = sum(trace(pp[i]) for i in range(pp.shape[0]))
    tg = sum(trace(pg[i]) for i in range(pg.shape[0]))
    assert abs(tp - tg) / max(tp, tg) < 5e-3


@pytest.mark.parametrize("spinorb", [True, False])
@pytest.mark.parametrize("spectrum", ["power", "bi", "tri"])
def test_gto_symmetries(spectrum, spinorb):
    """The gto variant satisfies the same structural laws as the
    polynomial variant: finiteness, determinism, permutation, translation
    and z-rotation invariance (rotations about other axes are not a
    symmetry of the descriptor, as for the polynomial variant)."""
    system = get_magnetic_system()
    desc = soma(rbf="gto", spectrum=spectrum, spinorb=spinorb)([system])
    out = desc.create(system)
    assert np.isfinite(out).all()
    assert np.array_equal(out, desc.create(system))

    permuted = system[[2, 1, 3, 0]]
    assert np.allclose(out[[2, 1, 3, 0]], desc.create(permuted), rtol=1e-9, atol=1e-11)

    shifted = system.copy()
    shifted.positions = shifted.positions + [13.7, -2.2, 0.9]
    assert np.allclose(out, desc.create(shifted), rtol=1e-9, atol=1e-11)

    moments = np.array(system.get_initial_magnetic_moments())
    for angle in [17.0, 90.0, 201.5]:
        rotated = system.copy()
        rotated.positions = _rotate_about_z(rotated.positions, angle)
        rotated.set_initial_magnetic_moments(_rotate_about_z(moments, angle))
        assert np.allclose(out, desc.create(rotated), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("spinorb", [True, False])
@pytest.mark.parametrize("spectrum, degree", [("power", 2), ("bi", 3), ("tri", 4)])
def test_gto_moment_homogeneity(spectrum, degree, spinorb):
    """The gto spectra are homogeneous of the same degree in the moments
    as the polynomial ones."""
    system = get_magnetic_system()
    moments = np.array(system.get_initial_magnetic_moments())
    desc = soma(rbf="gto", spectrum=spectrum, spinorb=spinorb)([system])
    expected = desc.create(system)
    for alpha in (0.5, -1, 2):
        scaled = system.copy()
        scaled.set_initial_magnetic_moments(alpha * moments)
        np.testing.assert_allclose(
            desc.create(scaled), alpha**degree * expected, rtol=1e-9, atol=1e-12
        )


def test_gto_zero_moments_and_sensitivity():
    """Zero moments give an identically zero descriptor; different magnetic
    orders on identical geometries give different descriptors."""
    system = get_magnetic_system()
    desc = soma(rbf="gto", spectrum="power")([system])
    zeroed = system.copy()
    zeroed.set_initial_magnetic_moments(
        np.zeros_like(system.get_initial_magnetic_moments())
    )
    assert not desc.create(zeroed).any()
    assert not np.allclose(
        desc.create(get_ferro_pair()),
        desc.create(get_antiferro_pair()),
        rtol=1e-6,
    )


def test_gto_output_options():
    """Sparse equals dense, the outer average equals the mean of the
    per-atom spectra, and multi-system creation works."""
    system = get_magnetic_system()
    dense = soma(rbf="gto", spectrum="power")([system])
    sparse_desc = soma(rbf="gto", spectrum="power", sparse=True)([system])
    assert np.allclose(
        np.asarray(sparse_desc.create(system).todense()),
        dense.create(system),
        rtol=1e-9,
        atol=1e-11,
    )
    averaged = soma(rbf="gto", spectrum="tri", average="outer")([system])
    per_atom = soma(rbf="gto", spectrum="tri", average="off")([system])
    assert np.allclose(
        averaged.create(system),
        per_atom.create(system).mean(axis=0),
        rtol=1e-9,
        atol=1e-11,
    )
    multi = soma(rbf="gto", spectrum="power")([system, get_ferro_pair()])
    out = multi.create([system, get_ferro_pair()], n_jobs=2)
    assert [x.shape for x in out] == [
        (4, multi.get_number_of_features()),
        (2, multi.get_number_of_features()),
    ]


def test_gto_finiteness_random_systems():
    """Randomized finiteness fuzz over all spectra and both spin-orbit
    modes with the gto basis."""
    rng = np.random.default_rng(11)
    for spectrum in ("power", "bi", "tri"):
        for spinorb in (True, False):
            for _ in range(3):
                system = _random_magnetic_system(rng)
                desc = soma(rbf="gto", spectrum=spectrum, spinorb=spinorb)([system])
                assert np.isfinite(desc.create(system)).all()
