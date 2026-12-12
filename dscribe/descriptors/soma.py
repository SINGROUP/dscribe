"""Copyright 2019 DScribe developers

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import ase.data
import numpy as np
from ase import Atoms
from scipy.linalg import inv, sqrtm
from scipy.special import gamma

import dscribe.ext
from dscribe.descriptors.descriptorlocal import DescriptorLocal


def get_extended_magsystem(system, radial_cutoff):
    """Used to create a periodically extended system that also carries the
    magnetic moments of the original system.

    Args:
        system (ase.Atoms): The original periodic system with vector magnetic
            moments.
        radial_cutoff (float): The radial cutoff to use in constructing the
            extended system.

    Returns:
        ase.Atoms: The new extended system.
    """
    # Determine the upper limit of how many copies we need in each cell vector
    # direction. We take as many copies as needed to reach the radial cutoff.
    # Notice that we need to use vectors that are perpendicular to the cell
    # vectors to ensure that the correct atoms are included for non-cubic
    # cells.
    cell = np.array(system.get_cell())
    a1, a2, a3 = cell[0], cell[1], cell[2]
    b1 = np.cross(a2, a3, axis=0)
    b2 = np.cross(a3, a1, axis=0)
    b3 = np.cross(a1, a2, axis=0)
    p1 = np.dot(a1, b1) / np.dot(b1, b1) * b1  # Projections onto perpendicular vectors
    p2 = np.dot(a2, b2) / np.dot(b2, b2) * b2
    p3 = np.dot(a3, b3) / np.dot(b3, b3) * b3
    xyz_arr = np.linalg.norm(np.array([p1, p2, p3]), axis=1)
    cell_images = np.ceil(radial_cutoff / xyz_arr)
    nx = int(cell_images[0])
    ny = int(cell_images[1])
    nz = int(cell_images[2])

    n_atoms = len(system)
    n_rep = int(np.prod(2 * np.array([nx, ny, nz]) + 1))  # Number of copies
    ext_pos = np.tile(system.get_positions(), (n_rep, 1))

    # Calculate the extended system positions so that the original cell
    # stays in place: both in space and in index
    i_curr = 0
    for m0 in np.append(np.arange(0, nx + 1), np.arange(-nx, 0)):
        for m1 in np.append(np.arange(0, ny + 1), np.arange(-ny, 0)):
            for m2 in np.append(np.arange(0, nz + 1), np.arange(-nz, 0)):
                ext_pos[i_curr : i_curr + n_atoms] += np.dot((m0, m1, m2), cell)
                i_curr += n_atoms

    magmoms = np.asarray(system.get_initial_magnetic_moments())
    ext_magmoms = np.tile(magmoms, (n_rep, 1))
    ext_numbers = np.tile(system.get_atomic_numbers(), n_rep)

    extended_system = Atoms(
        positions=ext_pos,
        magmoms=ext_magmoms,
        numbers=ext_numbers,
    )

    return extended_system


class SOMA(DescriptorLocal):
    """Class for the SOMA descriptor, a SOAP-like descriptor for magnetic
    systems. The descriptor is built on vector spherical harmonics and
    couples the magnetic moments of the neighbouring atoms to the orbital
    angular momentum, which enables separating the spectra of different
    magnetic orders also for structures that are otherwise identical.

    The magnetic moments are required as vectors, i.e. the given systems
    must have initial magnetic moments of shape (n_atoms, 3).

    The radial basis is a discretized, orthonormalized polynomial basis. The
    descriptor supports three output spectra:

    * "power": a second-order power spectrum that couples the expansion
      coefficients of the vector spherical harmonics.
    * "bi": a bispectrum-like third-order spectrum.
    * "tri": a trispectrum-like fourth-order spectrum (default).
    """

    def __init__(
        self,
        rcut,
        nmax,
        lmax,
        sigma=1.0,
        rbf="polynomial",
        species=None,
        periodic=False,
        crossover=True,
        spinorb=True,
        spectrum="tri",
        average="off",
        sparse=False,
        dtype="float64",
    ):
        """
        Args:
            rcut (float): A cutoff for local region in angstroms. Should be
                bigger than 1 angstrom.
            nmax (int): The number of radial basis functions.
            lmax (int): The maximum degree of spherical harmonics.
            species (iterable): The chemical species as a list of atomic
                numbers or as a list of chemical symbols. Notice that this is not
                the atomic numbers that are present for an individual system, but
                should contain all the elements that are ever going to be
                encountered when creating the descriptors for a set of systems.
                Keeping the number of chemical species as low as possible is
                preferable.
            sigma (float): The standard deviation of the gaussians used to expand the
                atomic density.
            periodic (bool): Determines whether the system is considered to be
                periodic.
            crossover (bool): Determines if crossover of atomic types should
                be included in the spectrum. If enabled, the spectrum is
                calculated over all unique species combinations Z and Z'. If
                disabled, the spectrum does not contain cross-species
                information and is only run over each unique species Z.
            spinorb (bool): Determines whether spin-orbit coupling is included.
                If enabled, the magnetic quantum numbers are coupled to the
                spin; if disabled, only the orbital angular momentum is used.
            spectrum (str): The output spectrum type. The available options
                are:

                * "power": Power spectrum.
                * "bi": Bispectrum-like third-order spectrum.
                * "tri": Trispectrum-like fourth-order spectrum.
            average (str): The averaging mode over the centers of interest.
                Valid options are:

                * "off": No averaging.
                * "inner": Averaging over sites before summing up the magnetic
                  quantum numbers.
                * "outer": Averaging over the spectrum of different sites.
                * "multipole": Averaging the expansion coefficients over the
                  sites before forming the higher-order spectra.
            sparse (bool): Whether the output should be a sparse matrix or a
                dense numpy array.
            dtype (str): The data type of the output. Valid options are
                "float32" and "float64".
        """
        super().__init__(periodic=periodic, sparse=sparse, dtype=dtype, average=average)

        # Setup the involved chemical species
        self.species = species

        # Test that general settings are valid
        if sigma <= 0:
            raise ValueError(
                "Only positive gaussian width parameters 'sigma' are allowed."
            )
        self._eta = 1 / (2 * sigma**2)
        self._sigma = sigma

        if lmax < 0:
            raise ValueError(f"lmax cannot be negative. lmax={lmax}")
        if lmax > 19:
            raise ValueError(f"Currently lmax cannot exceed 19 in SOMA. lmax={lmax}")
        if nmax < 1:
            raise ValueError(
                f"Must have at least one radial basis function. nmax={nmax}"
            )

        supported_spectrum = {"power", "bi", "tri"}
        if spectrum not in supported_spectrum:
            raise ValueError(
                f"Invalid spectrum mode '{spectrum}' given. Please use "
                f"one of the following: {supported_spectrum}"
            )

        supported_rbf = {"polynomial", "gto"}
        if rbf not in supported_rbf:
            raise ValueError(
                f"Invalid radial basis function '{rbf}' given. Please use "
                f"one of the following: {supported_rbf}"
            )

        supported_average = {"off", "multipole", "inner", "outer"}
        if average not in supported_average:
            raise ValueError(
                f"Invalid average mode '{average}' given. Please use "
                f"one of the following: {supported_average}"
            )

        if spectrum == "power" and average == "multipole":
            raise ValueError(
                "The spectrum mode 'power' does not support the average mode "
                "'multipole'. Please use one of the following averages with "
                "the power spectrum: 'off', 'inner', 'outer'."
            )

        if rcut <= 1:
            raise ValueError(
                f"The radial cutoff should be bigger than 1 angstrom. rcut={rcut}"
            )

        self._rcut = rcut
        self._nmax = nmax
        self._lmax = lmax
        self._rbf = rbf
        self.crossover = crossover
        self.spinorb = spinorb
        self._spectrum = spectrum

    def create(
        self, system, centers=None, n_jobs=1, only_physical_cores=False, verbose=False
    ):
        """Return the SOMA output for the given systems and given centers.

        Args:
            system (:class:`ase.Atoms` or list of :class:`ase.Atoms`): One or
                many atomic structures. The systems must have vector-valued
                initial magnetic moments of shape (n_atoms, 3).
            centers (list): Centers where to calculate SOMA. Can be provided
                as cartesian positions or atomic indices. If no centers are
                defined, the SOMA output will be created for all atoms in the
                system. When calculating SOMA for multiple systems, provide
                the centers as a list for each system.
            n_jobs (int): Number of parallel jobs to instantiate. Parallellizes
                the calculation across samples. Defaults to serial calculation
                with n_jobs=1. If a negative number of jobs is used, the number of
                jobs will be calculated with, n_cpus + n_jobs, where n_cpus is the
                amount of CPUs as reported by the OS. With only_physical_cores
                you can control which types of CPUs are counted in n_cpus.
            only_physical_cores (bool): If a negative n_jobs is given,
                determines which types of CPUs are used in calculating the
                number of jobs. If set to False (default), also virtual CPUs
                are counted.  If set to True, only physical CPUs are counted.
            verbose(bool): Controls whether to print the progress of each job
                into to the console.

        Returns:
            np.ndarray | sparse.COO: The SOMA output for the given systems
            and centers. The return type depends on the 'sparse'-attribute.
            The first dimension is determined by the amount of centers and
            systems and the second dimension is determined by the
            get_number_of_features()-function. When multiple systems are
            provided the results are ordered by the input order of systems
            and their centers.
        """
        # Validate input / combine input arguments
        if isinstance(system, Atoms):
            system = [system]
            centers = [centers]
        n_samples = len(system)
        if centers is None:
            inp = [(i_sys,) for i_sys in system]
        else:
            n_pos = len(centers)
            if n_pos != n_samples:
                raise ValueError(
                    "The given number of centers does not match the given "
                    "number of systems."
                )
            inp = list(zip(system, centers))

        # Determine if the outputs have a fixed size
        n_features = self.get_number_of_features()
        static_size = None
        if self.average != "off":
            static_size = [n_features]
        else:
            if centers is None:
                n_centers = len(inp[0][0])
            else:
                first_sample, first_pos = inp[0]
                if first_pos is not None:
                    n_centers = len(first_pos)
                else:
                    n_centers = len(first_sample)

            def is_static():
                for i_job in inp:
                    if centers is None:
                        if len(i_job[0]) != n_centers:
                            return False
                    else:
                        if i_job[1] is not None:
                            if len(i_job[1]) != n_centers:
                                return False
                        else:
                            if len(i_job[0]) != n_centers:
                                return False
                return True

            if is_static():
                static_size = [n_centers, n_features]

        # Create in parallel
        output = self.create_parallel(
            inp,
            self.create_single,
            n_jobs,
            static_size,
            only_physical_cores,
            verbose=verbose,
        )

        return output

    def create_single(
        self, system, centers=None, return_descriptor=True, return_derivatives=False
    ):
        """Return the SOMA output for the given system and given centers.

        Args:
            system (:class:`ase.Atoms` | :class:`.System`): Input system with
                vector-valued initial magnetic moments of shape (n_atoms, 3).
            centers (list): Cartesian positions or atomic indices. If
                specified, the SOMA spectrum will be created for these points.
                If no centers are defined, the SOMA output will be created
                for all atoms in the system.
            return_descriptor: Whether to return the descriptor
            return_derivatives: Whether to return the derivatives

        Returns:
            np.ndarray | sparse.COO: The SOMA output for the
            given system and centers. The return type depends on the
            'sparse'-attribute. The first dimension is given by the number of
            centers and the second dimension is determined by the
            get_number_of_features()-function.
        """
        if return_derivatives:
            raise NotImplementedError(
                "Derivatives are not currently supported by the SOMA descriptor."
            )

        # Validate and normalize system
        self.validate_positions(system.get_positions())
        self.validate_atomic_numbers(system.get_atomic_numbers())
        self.validate_magmoms(system)
        pbc = self.validate_pbc(system.get_pbc())
        self.validate_cell(system.get_cell(), pbc)

        cutoff_padding = self.get_cutoff_padding()
        centers = self.prepare_centers(system, centers)
        n_centers = centers.shape[0]
        soma_mat = self.init_descriptor_array(n_centers)

        # Create the extended system if periodicity is requested
        if self.periodic:
            system = get_extended_magsystem(system, self._rcut + cutoff_padding)

        # Get the radial basis. The polynomial variant is discretized and
        # integrated numerically in the extension; the gaussian variant
        # (gto) is evaluated analytically there.
        if self._rbf == "gto":
            alphas, betas = self.get_basis_gto(self._rcut, self._nmax, self._lmax + 1)
            alphas = alphas.flatten()
            betas = betas.flatten()
            calc = dscribe.ext.soma_general_gto
        else:
            alphas, betas = self.get_basis_poly(self._rcut, self._nmax)
            betas = betas.flatten()
            calc = dscribe.ext.soma_general

        # Get atoms positions and species in sorted and flattened format
        n_atoms = len(system)
        positions, magmoms, z_sorted = self.flatten_positions_magmoms(system)
        sorted_species = self._atomic_numbers
        n_species = len(sorted_species)

        # Calculate with extension
        calc(
            soma_mat,
            positions,
            magmoms,
            centers,
            z_sorted,
            sorted_species,
            self._rcut,
            cutoff_padding,
            n_atoms,
            n_species,
            self._nmax,
            self._lmax,
            n_centers,
            self._eta,
            alphas,
            betas,
            self.crossover,
            self.spinorb,
            self._spectrum,
            self.average,
        )

        # Averaged output is a global descriptor, and thus the first dimension
        # is squeezed out to keep the output size consistent with the size of
        # other global descriptors.
        if self.average != "off":
            soma_mat = np.squeeze(soma_mat, axis=0)

        return soma_mat

    def derivatives(self, system, *args, **kwargs):
        raise NotImplementedError(
            "Derivatives are not currently supported by the SOMA descriptor."
        )

    def derivatives_single(self, system, *args, **kwargs):
        raise NotImplementedError(
            "Derivatives are not currently supported by the SOMA descriptor."
        )

    def validate_magmoms(self, system):
        """Used to validate the magnetic moments of the given system.

        Args:
            system (ase.Atoms): The system to validate.

        Returns:
            np.ndarray: The magnetic moments as a (n_atoms, 3) array.
        """
        magmoms = np.asarray(system.get_initial_magnetic_moments())
        if magmoms.ndim != 2 or magmoms.shape[1] != 3:
            raise ValueError(
                "SOMA requires vector-valued magnetic moments. Please provide "
                "the initial magnetic moments as a (n_atoms, 3) array, e.g. "
                "with ase.Atoms.set_initial_magnetic_moments."
            )
        if np.isnan(magmoms).any():
            raise ValueError(
                "The given system has a NaN value in the magnetic moments."
            )
        return magmoms

    def prepare_centers(self, system, centers=None):
        """Validates and prepares the centers for the C++ extension."""

        # Check if periodic is valid
        if self.periodic:
            cell = system.get_cell()
            if np.cross(cell[0], cell[1]).dot(cell[2]) == 0:
                raise ValueError("System doesn't have cell to justify periodicity.")

        # Setup the local positions
        if centers is None:
            list_positions = system.get_positions()
        else:
            # Check validity of position definitions and create final cartesian
            # position list
            error = ValueError(
                "The argument 'centers' should contain a non-empty "
                "one-dimensional list of"
                " atomic indices or a two-dimensional "
                "list of cartesian coordinates with x, y and z components."
            )
            if not isinstance(centers, (list, tuple, np.ndarray)) or len(centers) == 0:
                raise error
            list_positions = []
            for i in centers:
                if np.issubdtype(type(i), np.integer):
                    list_positions.append(system.get_positions()[i])
                elif isinstance(i, (list, tuple, np.ndarray)):
                    if len(i) != 3:
                        raise error
                    list_positions.append(i)
                else:
                    raise error

        return np.asarray(list_positions)

    def get_cutoff_padding(self):
        """The radial cutoff is extended by adding a padding that depends on
        the used used sigma value. The padding is chosen so that the gaussians
        decay to the specified threshold value at the cutoff distance.
        """
        threshold = 0.001
        cutoff_padding = self._sigma * np.sqrt(-2 * np.log(threshold))
        return cutoff_padding

    def get_number_of_features(self):
        """Used to inquire the final number of features that this descriptor
        will have.

        Returns:
            int: Number of features for this descriptor.
        """
        n_elem = len(self._atomic_numbers)
        n_elem_radial = n_elem * self._nmax
        lmax = self._lmax
        nmax = self._nmax

        if self.spinorb is True:
            if self._spectrum == "power":
                if self.crossover:
                    return int(
                        n_elem_radial
                        * (9 * n_elem_radial + 6 * nmax + 3)
                        / 2
                        * (lmax + 1)
                    )
                else:
                    return int(n_elem_radial * (15 * nmax + 3) / 2 * (lmax + 1))

            elif self._spectrum == "bi":
                lind = 0
                for l1 in range(lmax + 1):
                    for l2 in range(lmax + 1):
                        lstat = abs(l1 - l2)
                        lfin = min(l1 + l2, lmax)
                        if lstat <= lfin:
                            lind += lfin - lstat + 1
                if self.crossover:
                    return int(2 * 27 * n_elem * n_elem * nmax**3 * lind)
                else:
                    return int(2 * 27 * n_elem * nmax**3 * lind)

            elif self._spectrum == "tri":
                lind = 0
                for l1 in range(lmax + 1):
                    for l2 in range(lmax + 1):
                        for l3 in range(lmax + 1):
                            for l4 in range(lmax + 1):
                                lstat = max([abs(l1 - l2), abs(l3 - l4)])
                                lfin = min([l1 + l2, l3 + l4, lmax])
                                if lstat <= lfin:
                                    lind += lfin - lstat + 1
                if self.crossover:
                    return int(2 * n_elem * (n_elem + 1) / 2 * lind * 81 * nmax**4)
                else:
                    return int(2 * n_elem * lind * 81 * nmax**4)

        elif self.spinorb is False:
            if self._spectrum == "power":
                if self.crossover:
                    return int(n_elem_radial * (n_elem_radial + 1) / 2 * (lmax + 1) * 2)
                else:
                    return int(n_elem_radial * (nmax + 1) / 2 * (lmax + 1) * 2)

            elif self._spectrum == "bi":
                lind = 0
                for l1 in range(lmax + 1):
                    for l2 in range(lmax + 1):
                        lstat = abs(l1 - l2)
                        lfin = min(l1 + l2, lmax)
                        if lstat <= lfin:
                            lind += lfin - lstat + 1
                if self.crossover:
                    return int(2 * n_elem * n_elem * lind * nmax**3)
                else:
                    return int(2 * n_elem * lind * nmax**3)

            elif self._spectrum == "tri":
                lind = 0
                for l1 in range(lmax + 1):
                    for l2 in range(lmax + 1):
                        for l3 in range(lmax + 1):
                            for l4 in range(lmax + 1):
                                lstat = max([abs(l1 - l2), abs(l3 - l4)])
                                lfin = min([l1 + l2, l3 + l4, lmax])
                                if lstat <= lfin:
                                    lind += lfin - lstat + 1
                if self.crossover:
                    return int(2 * n_elem * (n_elem + 1) / 2 * lind * 3 * nmax**4)
                else:
                    return int(2 * n_elem * lind * 3 * nmax**4)

    def get_veclocation(self, species):
        """Can be used to query the location of a species combination in the
        the flattened output.

        Args:
            species(tuple): A tuple containing a pair of species as chemical
                symbols or atomic numbers. The tuple can be for example ("H", "O").

        Returns:
            slice: slice containing the location of the specified species
            combination. The location is given as a python slice-object, that
            can be directly used to target ranges in the output.

        Raises:
            ValueError: If the requested species combination is not in the
                output or if invalid species defined.
        """
        # Check that the corresponding part is calculated
        if len(species) != 2:
            raise ValueError("Please use a pair of atomic numbers or chemical symbols.")

        # Change chemical elements into atomic numbers
        numbers = []
        for specie in species:
            if isinstance(specie, str):
                try:
                    specie = ase.data.atomic_numbers[specie]
                except KeyError:
                    raise ValueError(f"Invalid chemical species: {specie}")
            numbers.append(specie)

        # See if species defined
        for number in numbers:
            if number not in self._atomic_number_set:
                raise ValueError(
                    f"Atomic number {number} was not specified in the species."
                )

        # Change into internal indexing
        numbers = [self.atomic_number_to_index[x] for x in numbers]
        n_elem = self.n_elements

        if self._spectrum == "power":
            if numbers[0] > numbers[1]:
                numbers = list(reversed(numbers))
            i = numbers[0]
            j = numbers[1]

            if self.spinorb is True:
                n_elem_feat_symm = self._nmax * (self._nmax + 1) / 2 * 3 * (
                    self._lmax + 1
                ) + self._nmax * self._nmax * 6 * (self._lmax + 1)
            elif self.spinorb is False:
                n_elem_feat_symm = (
                    (self._lmax + 1) * self._nmax * (self._nmax + 1) / 2 * 2
                )

            if self.crossover:
                if self.spinorb is True:
                    n_elem_feat_unsymm = 9 * self._nmax * self._nmax * (self._lmax + 1)
                else:
                    n_elem_feat_unsymm = self._nmax * self._nmax * (self._lmax + 1) * 2

                n_elem_feat = n_elem_feat_symm if i == j else n_elem_feat_unsymm

                # The diagonal terms are symmetric and off-diagonal terms are
                # unsymmetric
                m_symm = i + int(j > i)
                m_unsymm = j + i * n_elem - i * (i + 1) / 2 - m_symm

                start = int(m_symm * n_elem_feat_symm + m_unsymm * n_elem_feat_unsymm)
                end = int(start + n_elem_feat)
            else:
                if i != j:
                    raise ValueError(
                        "Crossover is set to False. No cross-species output available"
                    )
                start = int(i * n_elem_feat_symm)
                end = int(start + n_elem_feat_symm)

        elif self._spectrum == "bi":
            i = numbers[0]
            j = numbers[1]

            lind = 0
            for l1 in range(self._lmax + 1):
                for l2 in range(self._lmax + 1):
                    lstat = abs(l1 - l2)
                    lfin = min([l1 + l2, self._lmax])
                    if lstat <= lfin:
                        lind += lfin - lstat + 1

            if self.spinorb is True:
                n_elem_feat = self._nmax**3 * 27 * lind * 2
            elif self.spinorb is False:
                n_elem_feat = self._nmax**3 * lind * 2

            if self.crossover:
                start = int(i * n_elem * n_elem_feat + j * n_elem_feat)
                end = int(start + n_elem_feat)
            else:
                if i != j:
                    raise ValueError(
                        "Crossover is set to False. No cross-species output available"
                    )
                start = int(i * n_elem_feat)
                end = int(start + n_elem_feat)

        elif self._spectrum == "tri":
            if numbers[0] > numbers[1]:
                numbers = list(reversed(numbers))
            i = numbers[0]
            j = numbers[1]

            lind = 0
            for l1 in range(self._lmax + 1):
                for l2 in range(self._lmax + 1):
                    for l3 in range(self._lmax + 1):
                        for l4 in range(self._lmax + 1):
                            lstat = max([abs(l1 - l2), abs(l3 - l4)])
                            lfin = min([l1 + l2, l3 + l4, self._lmax])
                            if lstat <= lfin:
                                lind += lfin - lstat + 1

            if self.spinorb is True:
                n_elem_feat = self._nmax**4 * 81 * lind * 2
            elif self.spinorb is False:
                n_elem_feat = self._nmax**4 * 3 * lind * 2

            if self.crossover:
                m_symm = i + int(j > i)
                m_unsymm = j + i * n_elem - i * (i + 1) / 2 - m_symm

                start = int((m_symm + m_unsymm) * n_elem_feat)
                end = int(start + n_elem_feat)
            else:
                if i != j:
                    raise ValueError(
                        "Crossover is set to False. No cross-species output available"
                    )
                start = int(i * n_elem_feat)
                end = int(start + n_elem_feat)

        return slice(start, end)

    def flatten_positions_magmoms(self, system, atomic_numbers=None):
        """Takes an ase Atoms object and returns flattened numpy arrays for the
        C-extension to use.

        Args:
            system (ase.atoms): The system to convert.
            atomic_numbers(): The atomic numbers to consider. Atoms that do not
                have these atomic numbers are ignored.

        Returns:
            (np.ndarray, np.ndarray, np.ndarray): Returns the positions and
            magnetic moments flattened and sorted by atomic number, and the
            atomic numbers flattened and sorted by atomic number.
        """
        Z = system.get_atomic_numbers()
        pos = system.get_positions()
        magmoms = np.asarray(system.get_initial_magnetic_moments())

        # Get a sorted list of atom types
        if atomic_numbers is not None:
            atomtype_set = set(atomic_numbers)
        else:
            atomtype_set = set(Z)
        atomic_numbers_sorted = np.sort(list(atomtype_set))

        # Form a flattened list of atomic positions, sorted by atomic type
        pos_lst = []
        z_lst = []
        magmoms_lst = []
        for atomtype in atomic_numbers_sorted:
            condition = Z == atomtype
            pos_onetype = pos[condition]
            z_onetype = Z[condition]
            magmoms_onetype = magmoms[condition]
            pos_lst.append(pos_onetype)
            z_lst.append(z_onetype)
            magmoms_lst.append(magmoms_onetype)
        positions_sorted = np.concatenate(pos_lst, axis=0)
        magmoms_sorted = np.concatenate(magmoms_lst, axis=0)
        atomic_numbers_sorted = np.concatenate(z_lst).ravel()

        return positions_sorted, magmoms_sorted, atomic_numbers_sorted

    def get_basis_poly(self, r_cut, n_max):
        """Used to calculate discrete vectors for the polynomial basis functions.

        Args:
            r_cut(float): Radial cutoff.
            n_max(int): Number of polynomial radial bases.

        Returns:
            (np.ndarray, np.ndarray): Tuple containing the evaluation points in
            radial direction as the first item, and the corresponding
            orthonormalized polynomial radial basis set as the second item.
        """
        # Calculate the overlap of the different polynomial functions in a
        # matrix S. These overlaps defined through the dot product over the
        # radial coordinate are analytically calculable: Integrate[(rc - r)^(a
        # + 2) (rc - r)^(b + 2) r^2, {r, 0, rc}]. Then the weights B that make
        # the basis orthonormal are given by B=S^{-1/2}
        S = np.zeros((n_max, n_max), dtype=np.float64)
        for i in range(1, n_max + 1):
            for j in range(1, n_max + 1):
                S[i - 1, j - 1] = (2 * (r_cut) ** (7 + i + j)) / (
                    (5 + i + j) * (6 + i + j) * (7 + i + j)
                )

        # Get the beta factors that orthonormalize the set with Löwdin
        # orthonormalization
        betas = sqrtm(np.linalg.inv(S))

        # If the result is complex, the calculation is currently halted.
        if betas.dtype == np.complex128:
            raise ValueError(
                "Could not calculate normalization factors for the radial "
                "basis in the domain of real numbers. Lowering the number of "
                "radial basis functions (n_max) or increasing the radial "
                "cutoff (r_cut) is advised."
            )

        # The radial basis is integrated in a very specific nonlinearly spaced
        # grid given by rx
        x = np.zeros(100)
        x[0] = -0.999713726773441234
        x[1] = -0.998491950639595818
        x[2] = -0.996295134733125149
        x[3] = -0.99312493703744346
        x[4] = -0.98898439524299175
        x[5] = -0.98387754070605702
        x[6] = -0.97780935848691829
        x[7] = -0.97078577576370633
        x[8] = -0.962813654255815527
        x[9] = -0.95390078292549174
        x[10] = -0.94405587013625598
        x[11] = -0.933288535043079546
        x[12] = -0.921609298145333953
        x[13] = -0.90902957098252969
        x[14] = -0.895561644970726987
        x[15] = -0.881218679385018416
        x[16] = -0.86601468849716462
        x[17] = -0.849964527879591284
        x[18] = -0.833083879888400824
        x[19] = -0.815389238339176254
        x[20] = -0.79689789239031448
        x[21] = -0.77762790964949548
        x[22] = -0.757598118519707176
        x[23] = -0.736828089802020706
        x[24] = -0.715338117573056447
        x[25] = -0.69314919935580197
        x[26] = -0.670283015603141016
        x[27] = -0.64676190851412928
        x[28] = -0.622608860203707772
        x[29] = -0.59784747024717872
        x[30] = -0.57250193262138119
        x[31] = -0.546597012065094168
        x[32] = -0.520158019881763057
        x[33] = -0.493210789208190934
        x[34] = -0.465781649773358042
        x[35] = -0.437897402172031513
        x[36] = -0.409585291678301543
        x[37] = -0.380872981624629957
        x[38] = -0.351788526372421721
        x[39] = -0.322360343900529152
        x[40] = -0.292617188038471965
        x[41] = -0.26258812037150348
        x[42] = -0.23230248184497397
        x[43] = -0.201789864095735997
        x[44] = -0.171080080538603275
        x[45] = -0.140203137236113973
        x[46] = -0.109189203580061115
        x[47] = -0.0780685828134366367
        x[48] = -0.046871682421591632
        x[49] = -0.015628984421543083
        x[50] = 0.0156289844215430829
        x[51] = 0.046871682421591632
        x[52] = 0.078068582813436637
        x[53] = 0.109189203580061115
        x[54] = 0.140203137236113973
        x[55] = 0.171080080538603275
        x[56] = 0.201789864095735997
        x[57] = 0.23230248184497397
        x[58] = 0.262588120371503479
        x[59] = 0.292617188038471965
        x[60] = 0.322360343900529152
        x[61] = 0.351788526372421721
        x[62] = 0.380872981624629957
        x[63] = 0.409585291678301543
        x[64] = 0.437897402172031513
        x[65] = 0.465781649773358042
        x[66] = 0.49321078920819093
        x[67] = 0.520158019881763057
        x[68] = 0.546597012065094168
        x[69] = 0.572501932621381191
        x[70] = 0.59784747024717872
        x[71] = 0.622608860203707772
        x[72] = 0.64676190851412928
        x[73] = 0.670283015603141016
        x[74] = 0.693149199355801966
        x[75] = 0.715338117573056447
        x[76] = 0.736828089802020706
        x[77] = 0.75759811851970718
        x[78] = 0.77762790964949548
        x[79] = 0.79689789239031448
        x[80] = 0.81538923833917625
        x[81] = 0.833083879888400824
        x[82] = 0.849964527879591284
        x[83] = 0.866014688497164623
        x[84] = 0.881218679385018416
        x[85] = 0.89556164497072699
        x[86] = 0.90902957098252969
        x[87] = 0.921609298145333953
        x[88] = 0.933288535043079546
        x[89] = 0.94405587013625598
        x[90] = 0.953900782925491743
        x[91] = 0.96281365425581553
        x[92] = 0.970785775763706332
        x[93] = 0.977809358486918289
        x[94] = 0.983877540706057016
        x[95] = 0.98898439524299175
        x[96] = 0.99312493703744346
        x[97] = 0.99629513473312515
        x[98] = 0.998491950639595818
        x[99] = 0.99971372677344123

        rx = r_cut * 0.5 * (x + 1)

        # Calculate the value of the orthonormalized polynomial basis at the rx
        # values
        fs = np.zeros([n_max, len(x)])
        for n in range(1, n_max + 1):
            fs[n - 1, :] = (r_cut - np.clip(rx, 0, r_cut)) ** (n + 2)

        gss = np.dot(betas, fs)

        return rx, gss

    def get_basis_gto(self, r_cut, n_max, l_max):
        """Used to calculate the alpha and beta prefactors for the gto-radial
        basis.

        Args:
            r_cut(float): Radial cutoff.
            n_max(int): Number of gto radial bases.
            l_max(int): Maximum angular momentum for which the basis is
                constructed.

        Returns:
            (np.ndarray, np.ndarray): The alpha and beta prefactors for all
            bases up to l_max.
        """
        # These are the values for where the different basis functions should
        # decay to: evenly spaced between 1 angstrom and r_cut.
        a = np.linspace(1, r_cut, n_max)
        threshold = 1e-3  # This is the fixed gaussian decay threshold

        alphas_full = np.zeros((l_max + 1, n_max))
        betas_full = np.zeros((l_max + 1, n_max, n_max))

        for l in range(0, l_max + 1):
            # The alphas are calculated so that the GTOs will decay to the
            # set threshold value at their respective cutoffs
            alphas = -np.log(threshold / np.power(a, l)) / a**2

            # Calculate the overlap matrix
            m = np.zeros((alphas.shape[0], alphas.shape[0]))
            m[:, :] = alphas
            m = m + m.transpose()
            S = 0.5 * gamma(l + 3.0 / 2.0) * m ** (-l - 3.0 / 2.0)

            # Get the beta factors that orthonormalize the set with Lowdin
            # orthonormalization
            betas = sqrtm(inv(S))

            # If the result is complex, the calculation is currently halted.
            if betas.dtype == np.complex128:
                raise ValueError(
                    "Could not calculate normalization factors for the radial "
                    "basis in the domain of real numbers. Lowering the number "
                    "of radial basis functions (nmax) or increasing the radial "
                    "cutoff (rcut) is advised."
                )

            alphas_full[l, :] = alphas
            betas_full[l, :, :] = betas

        return alphas_full, betas_full

    @property
    def species(self):
        return self._species

    @species.setter
    def species(self, value):
        """Used to check the validity of given atomic numbers and to initialize
        the C-memory layout for them.

        Args:
            value(iterable): Chemical species either as a list of atomic
                numbers or list of chemical symbols.
        """
        # The species are stored as atomic numbers for internal use.
        self._set_species(value)

        # Setup mappings between atom indices and types
        self.atomic_number_to_index = {}
        self.index_to_atomic_number = {}
        for i_atom, atomic_number in enumerate(self._atomic_numbers):
            self.atomic_number_to_index[atomic_number] = i_atom
            self.index_to_atomic_number[i_atom] = atomic_number
        self.n_elements = len(self._atomic_numbers)
