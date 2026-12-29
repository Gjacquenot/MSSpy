"""WAMIT import, ported from MSS ``HYDRO/vessels_wamit/wamit2vessel.m``.

``wamit2vessel`` reads the WAMIT (version 6) output files of a vessel and
returns the MSS vessel structure as a dictionary. The data are transformed from
WAMIT axes to forward-starboard-down axes.
"""

import warnings
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.constants import mssConstants
from .maneuvering import computeManeuveringModel

Array = NDArray[np.float64]

# Default total time constants in surge, sway and yaw (s) of the MSS examples
_DEFAULT_T_126 = {
    "tanker": [49.6, 3.6, 4.5],
    "fpso": [22.7, 3.1, 3.4],
    "semisub": [6.1, 3.1, 3.1],
}


def _numbers(text: str) -> Array:
    return np.array(text.replace(",", " ").split(), dtype=float)


def _table(lines: list) -> Array:
    """Rows of numbers, padded with zeros as MATLAB ``dlmread`` does."""
    rows = [_numbers(line) for line in lines if line.strip()]
    table = np.zeros((len(rows), max(row.size for row in rows)))
    for i, row in enumerate(rows):
        table[i, : row.size] = row
    return table


def readWamitMeanDrift(filename: str | Path, rho: float, g: float, ULEN: float) -> dict:
    """Read mean drift forces from a WAMIT ``.8`` or ``.9`` file.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/readWamitMeanDrift.m``:

    readWamitMeanDrift reads signed diagonal mean-drift coefficients from .8/.9.
    Supporting reader used by wamit2vessel.
    drift = readWamitMeanDrift(filename,rho,g,ULEN) returns the current MSS
    drift.w and drift.coeff{1:3} layout for physical DOFs 1, 2 and 6.
    Coefficients are loads per squared incident-wave amplitude: N/m^2 for
    surge/sway and Nm/m^2 for yaw. The reference remains the WAMIT body origin;
    this routine does not translate moments to CG. Axes are MSS FSD.
    Input must contain diagonal data on the 0:10:180 degree heading grid.
    The opposite half-plane is filled using port-starboard symmetry.

    Original author: Thor I. Fossen
    Date:   2026-10-28
    """
    if not all(np.isfinite(value) and value > 0 for value in (rho, g, ULEN)):
        raise ValueError("rho, g and ULEN must be positive numbers")
    data = _table(Path(filename).read_text().splitlines())
    if (
        data.shape[1] != 8
        or not np.all(np.isfinite(data))
        or np.any(data[:, 0] <= 0)
        or np.any(np.abs(data[:, 1] - data[:, 2]) > 1e-4)
    ):
        raise ValueError("Expected diagonal WAMIT .8/.9 data with positive periods")
    headings = np.unique(data[:, 1])
    if not np.array_equal(headings, np.arange(0, 181, 10)):
        raise ValueError("WAMIT drift headings must be 0:10:180 degrees")
    periods = np.unique(data[:, 0])[::-1]  # increasing frequency
    drift = {"w": 2 * np.pi / periods, "coeff": []}
    scales = rho * g * np.array([ULEN, ULEN, ULEN**2])
    for dof, sign, scale, parity in zip(
        (1, 2, 6), (1, 1, -1), scales, (1, -1, -1), strict=True
    ):
        selected = data[data[:, 3] == dof]
        values = np.full((periods.size, 36), np.nan)
        rows = np.argmax(selected[:, 0, None] == periods, axis=1)
        columns = np.searchsorted(headings, selected[:, 1])
        if len(selected) != periods.size * 19 or (
            len(set(zip(rows, columns, strict=True))) != len(selected)
        ):
            raise ValueError(f"Missing or duplicate drift data for DOF {dof}")
        values[rows, columns] = sign * scale * selected[:, 6]
        values[:, 19:] = parity * values[:, 17:0:-1]
        drift["coeff"].append(values)
    drift["reference"] = "WAMIT body origin"
    drift["axes"] = "MSS FSD"
    return drift


def _source(filename: str, extensions: tuple, choice: str | None, what: str) -> str:
    """Pick between the two WAMIT files that give the same quantity."""
    found = [e for e in extensions if Path(filename + e).is_file()]
    if choice is not None:
        if choice not in found:
            raise ValueError(f"There is no {filename + choice} file")
        return choice
    if len(found) == 2:
        raise ValueError(
            f"Both {extensions[0]} and {extensions[1]} exist: choose with {what}"
        )
    if not found:
        raise FileNotFoundError(f"No WAMIT {' or '.join(extensions)} file")
    return found[0]


def _rao(filename: str, T_rao: Array, scale: Array) -> dict:
    """Amplitudes and phases of a ``.2``, ``.3`` or ``.4`` file, mirrored."""
    data = _table(Path(filename).read_text().splitlines())
    periods, rows = np.unique(data[:, 0], return_inverse=True)
    angles, columns = np.unique(data[:, 1], return_inverse=True)
    amp = np.zeros((6, periods.size, angles.size))
    phase = np.zeros_like(amp)
    dof = data[:, 2].astype(int) - 1
    amp[dof, rows, columns] = data[:, 3]
    phase[dof, rows, columns] = data[:, 4]
    amp, phase = amp[:, ::-1], phase[:, ::-1]  # increasing frequency

    result = {"w": 2 * np.pi / periods[::-1], "amp": [], "phase": []}
    mirror = slice(17, 0, -1)  # WAMIT covers 0 to 180 degrees
    for i in range(6):
        a = amp[i] * scale[i]
        p = phase[i] * np.pi / 180 - min(0, T_rao[i]) * np.pi
        result["amp"].append(np.hstack((a[:, :19], a[:, mirror])))
        sign = np.pi if i in (1, 3, 5) else 0  # sway, roll and yaw are odd
        result["phase"].append(np.hstack((p[:, :19], sign + p[:, mirror])))
    return result


def wamit2vessel(
    filename: str | Path,
    T_draught: float,
    Lpp: float,
    Boa: float,
    T_126: ArrayLike | None = None,
    delta_zeta_345: ArrayLike | None = None,
    nonlinear_456: ArrayLike | None = None,
    rho_alt1: float | None = None,
    *,
    force_rao: str | None = None,
    drift: str | None = None,
) -> dict:
    """Return the vessel structure of the WAMIT files ``filename.*``.

    ``filename`` has no extension. ``force_rao`` chooses ".3" (diffraction) or
    ".2" (Haskind) and ``drift`` ".8" (momentum) or ".9" (pressure) when both
    files exist, where MATLAB asks. ``rho_alt1`` is the water density for the
    FRC file alternative 1, which has none. The damping inputs default to those
    of the MSS examples; ``T_126`` is required for other vessel names.

    Unlike MATLAB, nothing is plotted or saved.

    MATLAB documentation
    --------------------
    From ``HYDRO/vessels_wamit/wamit2vessel.m``:

    wamit2vessel reads WAMIT output and saves vesselname.mat beside this
      function in HYDRO/vessels_wamit, using the MSS vessel structure.

      vessel = wamit2vessel(filename)

    The Wamit GDF-file must be defined in GLOBAL COORDINATES, i.e. origin
    [Lpp/2 B/2 WL], see the Wamit manual. The axes are transformed from WAMIT
    axes to Forward-Starboard-Down (FSD) axes.

    From HYDRO/vessels_wamit, pass the source subfolder and filename:
      vessel = wamit2vessel(fullfile('tanker_wamitData','tanker'),10,246,46,'0000', ...
          [49.6 3.6 4.5],[0 0.1 0],[5 0 0]);
    See WAMIT-Vessels.md beside this function for all three examples.

    Damping inputs are collected before saving. Return accepts the proposed
    defaults for tanker, FPSO and semisub. They are saved in vessel.powerBased,
    like JSON-selected inputs in MSS-Capytaine exports. For scripted import:
      vessel = wamit2vessel('tanker',10,246,46,'0000', ...
          [49.6 3.6 4.5],[0 0.1 0],[5 0 0]);

    The equivalent maneuvering matrices are computed separately after import:
          vessel = computeManeuveringModel(vessel)
    This reuses the saved damping inputs with the Pierson-Moskowitz weighting
    in Fossen (2025), Eq. (7), at omega_p = 1.0 rad/s by default. Pass another
    frequency parameter explicitly to change the weighting.

    Inputs:
       filename (without extension, optionally including its folder) reads
                    and processes the following
                    WAMIT files:
                       *.1    added mass and damping
                       *.2    force RAOs from Haskind (vessel.forceRAO)
                       *.3    force RAOs from diffraction (vessel.forceRAO)
                       *.4    motion RAOs (vessel.motionRAO)
                       *.8    wave drift data from momentum (vessel.drift)
                       *.9    wave drift data from pressure (vessel.drift)
                       *.frc  rigid body mass parameters
                       *.out  output file

      T_draught (optionally)   Draught corresponding to GDF file
      Lpp (optionally)         Length between AP and FP corresponding to GDF file
      Boa (optionally)         Breadth over all/Beam corresponding to GDF file
      plot_flag (optionally):  '1000' plot A and B matrices
                                 '0100' plot force RAOs
                               '0010' plot motion RAOs
                               '0001' plot wave drift forces
                               '0000' NO PLOT
                               '1111' PLOT ALL
      T_126 (optional):       Total surge/sway/yaw decay time constants in seconds.
      delta_zeta_345 (optional): Additional heave/roll/pitch damping ratios.
      nonlinear_456 (optional): Nonnegative roll/pitch/yaw damping multipliers.
      Omitted or empty damping arguments prompt with editable defaults. A new
      vessel name has no default T_126 and requires explicit time constants.
      rho_alt1 (optional):    Positive, finite, real scalar water density (kg/m3)
                              for FRC-file alternative 1, which carries no
                              density. Default: mssConstants seawater density.
                              Ignored for alternative 2, which reads RHO from
                              the file.

    Outputs:
    vessel contains data in the following form:

       vessel.headings:                     headings
       vessel.velocities:                   velocities
       vessel.freqs:                        frequencies (A and B matrices)

       vessel.A(6,6,freqno,velno):          added mass matrix
       vessel.B(6,6,freqno,velno):          damping matrix
       vessel.C(6,6,freqno,velno):          spring stiffness matrix
       vessel.MRB(6,6):                     rigid-body mass matrix
       vessel.hydrodynamic_reference:      'Waterline' (WAMIT body origin)
       vessel.r_bG, vessel.r_bB:            3x1 FSD vectors from waterline to CG and CB
       (m)
       vessel.powerBased:                  Damping inputs and reference spectrum;
                                           no cached equivalent matrices.

       vessel.drift.
          coeff{1:3}(freqno,headno,velno): signed surge/sway/yaw per wave amplitude
          squared
          reference:                       WAMIT body origin (not translated to CG)
          w(1,freqno):                      circular wave frequencies

       vessel.forceRAO.
          amp{1:6}(freqno,headno,velno):    wave excitation force amplitudes
          phase{1:6}(freqno,headno,velno):  wave excitation force phases
          w(1,freqno):                      circular wave frequencies

       vessel.motionRAO.
          amp{1:6}(freqno-n,headno,velno):   wave motion RAO amplitudes
          phase{1:6}(freqno-n,headno,velno): wave motion RAO phases
          w(1,freqno-n):                     circular wave frequencies where n>=0
                                             is chosen such that w_o > w_min
                                             (typically w_min = 0.2 rad/s)
       vessel.main.
          name:  vessel name
          m:     mass
          rho    density of water
          nabla: displacement volume
          k44:   radius of inertia
          k55:   radius of inertia
          k66:   radius of inertia
          m:     mass
          CG:    centre of gravity  [LCG 0 VCG] w.r.t. Lpp/2 and Keel Line
          CB:    centre of buoyancy [LCB 0 VCB] w.r.t. Lpp/2 and Keel Line
          Lpp:   length between the perpendiculars
          Lwl:   length of water line
          T:     draught (water line)
          B:     breadth of ship
          C_B:  block coefficient
          S:    area of wetted surface
          GM_L: longitudinal metacentric height
          GM_T: transverse metacentric height

    -------------------------------------------------------------------------
    Original author: Thor I. Fossen
    Date:      2005-09-17 first version
    Revisions: 2008-02-15 Minor bug fixes
               2009-09-11 Using new viscous damping viscous.m
               2021-03-07 Minor bug fixes
               2022-12-20 Fixed incorrect mirroring of RAOs to 180-360 deg
               2023-04-17 Added a correction for LCF when computing GM_L
               2026-09-27 Removed viscous.m; power-based viscous damping is
                          computed separately by computeManeuveringModel
               2026-10-28 Export drift.w/coeff and correct mirrored drift headings.
               2026-11-02 FRC-file alternative detected from the file structure,
                          not from the magnitude of frc(5,1) (the mass of a
                          light body in alternative 2 can be under 1000);
                          rho_alt1 added as an optional input for alternative 1,
                          which carries no density (E. Krizman). The density is
                          validated when used for alternative 1.
    """
    filename = str(filename)
    name = Path(filename).stem
    if min(T_draught, Lpp, Boa) <= 0:
        raise ValueError("T_draught, Lpp and Boa must be positive")
    rho_alt1 = mssConstants().rho_water if rho_alt1 is None else rho_alt1

    def lines(extension: str) -> list:
        return Path(filename + extension).read_text().splitlines()

    if "19" not in lines(".pot"):
        raise ValueError("Run WAMIT with 19 headings 0:10:180 deg")

    main = {"name": name, "T": T_draught, "B": Boa, "Lpp": Lpp}
    vessel = {
        "main": main,
        "hydrodynamic_reference": "Waterline",
        "velocities": 0,
    }
    T_gdf = np.array([1, -1, -1])  # WAMIT to forward-starboard-down axes
    T_data = np.array([1, -1, 1, -1, 1, -1])  # WAMIT wave angles are negative
    Tscale = np.diag(np.concatenate((T_gdf, T_gdf)))
    T_rao = np.concatenate((T_gdf, T_gdf)) * T_data

    # Rigid-body mass parameters (*.frc)
    frc_lines = lines(".frc")[1:]  # the first line is the title
    frc = _table(frc_lines)
    fourth = [line for line in frc_lines if line.strip()][3]
    FRC_ALT = 1 if _numbers(fourth).size >= 3 else 2
    if FRC_ALT == 1:
        if not (np.isfinite(rho_alt1) and rho_alt1 > 0):
            raise ValueError("rho_alt1 must be a positive number")
        VCG = frc[1, 0]
        main.update(k44=frc[2, 0], k55=frc[3, 1], k66=frc[4, 2], k46=frc[2, 2])
        main["rho"] = rho_alt1
    else:
        MRB = Tscale @ frc[4:10, :6] @ Tscale
        vessel["MRB"] = MRB
        main["m"] = frc[4, 0]
        main["rho"] = frc[1, 0]
        main["k44"], main["k55"], main["k66"] = np.sqrt(np.diag(MRB)[3:] / main["m"])

    # Data of the WAMIT output file (*.out)
    C_wamit = None
    ULEN = None
    out = iter(lines(".out"))
    count = 0
    for txt in out:
        count += 1  # noqa: SIM113 (lines skipped with next() do not count)
        if "POTEN run date and starting time:" in txt:
            next(out)
            countstart = count
        if " Gravity:" in txt:
            Nfreqs = count - countstart - 2
            main["g"] = float(txt[11:25])
            if not 9.7 <= main["g"] <= 10:
                raise ValueError("Wrong acceleration of gravity in the WAMIT file")
        if "Length scale:" in txt:
            ULEN = float(txt[51:])
        if "Volumes (VOLX,VOLY,VOLZ):" in txt:
            main["nabla"] = _numbers(txt[28:]).sum() / 3
            mass = main["rho"] * main["nabla"]
            if FRC_ALT == 1:
                main["m"] = mass
                MRB = np.zeros((6, 6))
                MRB[[0, 1, 2], [0, 1, 2]] = mass
                MRB[0, 4] = MRB[4, 0] = mass * VCG
                MRB[1, 3] = MRB[3, 1] = -mass * VCG
                MRB[[3, 4, 5], [3, 4, 5]] = mass * np.array(
                    [main["k44"], main["k55"], main["k66"]]
                ) ** 2  # fmt: skip
                MRB[3, 5] = MRB[5, 3] = mass * main["k46"] ** 2
                vessel["MRB"] = Tscale @ MRB @ Tscale
            elif abs(mass - main["m"]) > 500e3:
                warnings.warn(
                    "The mass in the .frc file differs from the displaced mass: "
                    "rerun WAMIT with correct mass parameters",
                    stacklevel=2,
                )
        if " C(3,3),C(3,4),C(3,5):" in txt:
            rho_g = main["rho"] * main["g"]
            C3 = _numbers(txt[22:]) * rho_g * ULEN ** np.array([2, 3, 3])
            C4 = _numbers(next(out)[22:]) * rho_g * ULEN**4
            C5 = _numbers(next(out)[22:]) * rho_g * ULEN**4
            C_wamit = np.zeros((6, 6))
            C_wamit[2, 2:5] = C3
            C_wamit[3, 2:] = [C3[1], *C4]
            C_wamit[4, 2:] = [C3[2], C4[1], *C5]
            C_wamit = Tscale @ C_wamit @ Tscale
            vessel["C"] = np.repeat(C_wamit[:, :, None], Nfreqs, axis=2)
            main["GM_T"] = C_wamit[3, 3] / (main["m"] * main["g"])
            main["GM_L"] = C_wamit[4, 4] / (main["m"] * main["g"])
            if main["GM_T"] < 0 or main["GM_L"] < 0:
                raise ValueError("GM_T and GM_L must be positive")
        if "Center of Buoyancy" in txt:
            r_bB = T_gdf * _numbers(txt[32:])
            vessel["r_bB"] = r_bB
            main["CB"] = np.array([r_bB[0], r_bB[1], T_draught - r_bB[2]])
        if "Center of Gravity" in txt:
            if FRC_ALT == 2:
                r_bG = T_gdf * _numbers(txt[32:])
                vessel["r_bG"] = r_bG
                main["CG"] = np.array([r_bG[0], r_bG[1], T_draught - r_bG[2]])
            else:
                vessel["r_bG"] = np.array([0, 0, -VCG])
                main["CG"] = np.array([0, 0, T_draught + VCG])
    if C_wamit is None or ULEN is None:
        raise ValueError("The WAMIT .out file is incomplete")

    # Added mass and damping (*.1): periods -1 and 0 are zero and infinite
    data = _table(lines(".1"))
    if data.shape[1] < 5:
        data = np.pad(data, ((0, 0), (0, 5 - data.shape[1])))
    periods, index = np.unique(data[:, 0], return_inverse=True)
    if not (-1 in periods and 0 in periods):
        raise ValueError("Run WAMIT with periods -1 0 p1 p2 ... pn, p positive")
    freqs = np.concatenate(([0, 10], 2 * np.pi / periods[2:]))  # inf is 10 rad/s
    i, j = data[:, 1].astype(int) - 1, data[:, 2].astype(int) - 1
    Aij = np.zeros((6, 6, periods.size))
    Bij = np.zeros_like(Aij)
    Aij[i, j, index] = data[:, 3]
    Bij[i, j, index] = data[:, 4]
    order = np.argsort(freqs, kind="stable")
    vessel["freqs"] = freqs[order]
    exponent = np.array([3, 3, 3, 4, 4, 4])[:, None] + [0, 0, 0, 1, 1, 1]
    scale = main["rho"] * ULEN**exponent
    signs = np.outer(np.diag(Tscale), np.diag(Tscale))
    vessel["A"] = (signs * scale)[:, :, None] * Aij[:, :, order]
    vessel["B"] = (signs * scale)[:, :, None] * Bij[:, :, order] * vessel["freqs"]

    # Motion and force RAOs
    ulen_motion = np.array([1, 1, 1, ULEN, ULEN, ULEN])
    vessel["motionRAO"] = _rao(filename + ".4", T_rao, ulen_motion)
    extension = _source(filename, (".3", ".2"), force_rao, "force_rao")
    ulen_force = ULEN ** np.array([2, 2, 2, 3, 3, 3])
    rho_g = main["rho"] * main["g"]
    vessel["forceRAO"] = _rao(filename + extension, T_rao, rho_g * ulen_force)

    extension = _source(filename, (".8", ".9"), drift, "drift")
    vessel["drift"] = readWamitMeanDrift(
        filename + extension, main["rho"], main["g"], ULEN
    )
    vessel["headings"] = np.pi / 180 * np.arange(0, 351, 10)

    # Damping inputs, checked at the common reference frequency
    if T_126 is None:
        T_126 = _DEFAULT_T_126.get(name.lower())
        if T_126 is None:
            raise ValueError("Time constants T_126 are required for this vessel")
    delta_zeta_345 = [0, 0.1, 0] if delta_zeta_345 is None else delta_zeta_345
    nonlinear_456 = [5, 0, 0] if nonlinear_456 is None else nonlinear_456
    nonlinear_456 = np.asarray(nonlinear_456, dtype=float).ravel()
    if nonlinear_456.size != 3 or not np.all(
        np.isfinite(nonlinear_456) & (nonlinear_456 >= 0)
    ):
        raise ValueError("nonlinear_456 must hold three nonnegative numbers")
    checked = computeManeuveringModel(vessel, 1.0, T_126, delta_zeta_345)
    vessel["powerBased"] = {
        "T_126": np.asarray(T_126, dtype=float).ravel(),
        "delta_zeta_345": np.asarray(delta_zeta_345, dtype=float).ravel(),
        "nonlinear_456": nonlinear_456,
        **{k: checked["powerBased"][k] for k in ("omega_p", "spectrumType", "gamma")},
    }
    return vessel
