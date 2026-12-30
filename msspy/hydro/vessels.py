"""Vessel data files, ported from MSS ``HYDRO/utils``.

A vessel is a dictionary with the field names of the MATLAB ``vessel``
structure. The data files used by the ``CRAFT`` models are copies of those in
MSS and are part of this package.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

from .._matlab import mat2str

Array = NDArray[np.float64]

DATA = Path(__file__).parent / "vessel_data"


def resolveHydroVesselFile(matFile: str | Path) -> Path:
    """Return the path of a vessel data file.

    A path to an existing file is used as given; a bare file name is looked up
    in the data files of this package.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/resolveHydroVesselFile.m``:

    resolveHydroVesselFile locates an MSS hydrodynamic vessel MAT-file.
    filePath = resolveHydroVesselFile(matFile) first searches the HYDRO vessel
    catalogues belonging to the same MSS installation as this function. It then
    falls back to the MATLAB or GNU Octave search path. New catalogue folders
    can be found without refreshing a previously saved MSS path.

    Input:
      matFile: Vessel data filename, for example 'testShip.mat'

    Output:
      filePath: Absolute path to the vessel data file

    Original author: Thor I. Fossen
    Date:      2026-10-04
    """
    given = Path(matFile)
    if given.parent != Path() and given.is_file():
        return given
    for candidate in (DATA / given, given):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Unable to find vessel data file {str(matFile)!r}")


def loadVessel(matFile: str | Path) -> dict:
    """Load the ``vessel`` structure of a data file, as MATLAB ``load`` does."""
    path = resolveHydroVesselFile(matFile)
    vessel = loadmat(path, simplify_cells=True)["vessel"]
    for name in ("A", "B", "C"):  # keep (6, 6, n) when there is only one n
        if name in vessel and np.ndim(vessel[name]) == 2:
            vessel[name] = vessel[name][:, :, None]
    return vessel


def hydrodynamicReference(vessel: Mapping) -> tuple[str, Array]:
    """Return ``(reference, r_refG)``: the reference point of the vessel data.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/hydrodynamicReference.m``:

    Reference for the hydrodynamic matrices and RAOs, with the FSD lever arm
    from that reference to CG. WAMIT stores the waterline lever arm in r_bG.
    """
    reference = str(vessel["hydrodynamic_reference"])
    if reference.lower() == "cg":
        return "CG", np.zeros(3)
    if reference.lower() == "waterline":
        return "Waterline", np.asarray(vessel["r_bG"], dtype=float).ravel()
    raise ValueError(f"Unsupported hydrodynamic reference {reference!r}")


_PARTICULARS = (
    ("Lpp", "Length (L)", "m"),
    ("B", "Beam (B)", "m"),
    ("T", "Draft (T)", "m"),
    ("submergenceDepth", "Submergence depth", "m"),
    ("m", "Mass (m)", "kg"),
    ("rho", "Density of water (rho)", "kg/m^3"),
    ("nabla", "Volume displacement (nabla)", "m^3"),
    ("CG", "Center of gravity (r_bG)", "m"),
    ("CB", "Center of buoyancy (r_bB)", "m"),
    ("CF", "Center of flotation (r_bF)", "m"),
    ("GM_T", "Transverse metacentric height (GM_T)", "m"),
    ("GM_L", "Longitudinal metacentric height (GM_L)", "m"),
)
_MATRICES = (
    ("M", "System inertia matrix M = MRB + MA"),
    ("D", "Linear damping matrix D"),
    ("G", "Restoring matrix G"),
)


def displayHydroData(vessel: Mapping, display: bool = True) -> str:
    """Print the main particulars and the matrices M, D and G of a vessel.

    Return the text. With ``display=False`` nothing is printed. The matrices
    are those that the vessel has: run ``computeManeuveringModel`` for them.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/displayHydroData.m``:

    Display the available vessel particulars and maneuvering matrices.
    """
    lines = []
    main = vessel.get("main")
    if isinstance(main, Mapping):
        lines.append("VESSEL MAIN CHARACTERISTICS")
        for field, label, unit in _PARTICULARS:
            if field not in main:
                continue
            value = np.asarray(main[field])
            if value.dtype.kind in "iuf":
                text = mat2str(value.ravel(order="F"), 5)
                lines.append(f"{label:<43} {text} {unit}")
    for field, title in _MATRICES:
        if field not in vessel:
            continue
        matrix = np.atleast_2d(np.asarray(vessel[field], dtype=float))
        while matrix.ndim > 2:  # as MATLAB's matrix(i,j), the first page
            matrix = matrix[..., 0]
        lines += ["", title]
        for row in matrix:
            cells = (
                "         0 "
                if x == 0
                else f"{x:10.2e} ".replace("nan", "NaN").replace("inf", "Inf")
                for x in row
            )
            lines.append("".join(cells))
    text = "".join(f"{line}\n" for line in lines)
    if display:
        print(text, end="")
    return text
