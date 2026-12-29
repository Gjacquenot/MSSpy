"""Ship particulars, MSS ``CRAFT/SHIP/models``.

Each ``data*`` script is a function that returns its variables in a dictionary,
under the upstream names.
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ..library.constants import mssConstants

_DATA = Path(__file__).parent / "data"


def dataContainer() -> dict:
    """The container ship of Son and Nomoto (1982), L = 175 m.

    These are the parameters of ``container``.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/shipModels/dataContainer.m``:

    MCC_Container
    Parameters of container ship L = 175 m, where

    Reference:  Son og Nomoto (1982). On the Coupled Motion of Steering and
                Rolling of a High Speed Container Ship, Naval Architect of Ocean
                Engineering,
                20: 73-83. From J.S.N.A. , Japan, Vol. 150, 1981.

    Original author: Trygve Lauvdal
    Date:      12th May 1994
    Revisions: 18th July 2001 (Thor I. Fossen): added output U, changed order of
    x-vector
               20th July 2001 (Thor I. Fossen): changed my = 0.000238 to my = 0.007049
    """
    m, mx, my = 0.00792, 0.000238, 0.007049
    Ix, alphay, lx, ly = 0.0000176, 0.05, 0.0313, 0.0313
    Iz = 0.000456
    Jx, Jz, xG = 0.0000034, 0.000419, 0.0
    constant = mssConstants()
    data = {
        "m": m,
        "mx": mx,
        "my": my,
        "Ix": Ix,
        "alphay": alphay,
        "lx": lx,
        "ly": ly,
        "Iz": Iz,
        "Jx": Jx,
        "Jz": Jz,
        "xG": xG,
        "L": 175.0,
        "B": 25.40,
        "dF": 8.00,
        "g": constant.g,
        "dA": 9.00,
        "d": 8.50,
        "nabla": 21222.0,
        "KM": 10.39,
        "KB": 4.6154,
        "AR": 33.0376,
        "Delta": 1.8219,
        "D": 6.533,
        "GM": 0.3 / 175.0,
        "rho": constant.rho_water,
        "t": 0.175,
        "T": 0.0005,
    }
    data |= {
        "Xuu": -0.0004226,
        "Xvr": -0.00311,
        "Xrr": 0.00020,
        "Xphiphi": -0.00020,
        "Xvv": -0.00386,
        "Kv": 0.0003026,
        "Kr": -0.000063,
        "Kp": -0.0000075,
        "Kphi": -0.000021,
        "Kvvv": 0.002843,
        "Krrr": -0.0000462,
        "Kvvr": -0.000588,
        "Kvrr": 0.0010565,
        "Kvvphi": -0.0012012,
        "Kvphiphi": -0.0000793,
        "Krrphi": -0.000243,
        "Krphiphi": 0.00003569,
        "Yv": -0.0116,
        "Yr": 0.00242,
        "Yp": 0.0,
        "Yphi": -0.000063,
        "Yvvv": -0.109,
        "Yrrr": 0.00177,
        "Yvvr": 0.0214,
        "Yvrr": -0.0405,
        "Yvvphi": 0.04605,
        "Yvphiphi": 0.00304,
        "Yrrphi": 0.009325,
        "Yrphiphi": -0.001368,
        "Nv": -0.0038545,
        "Nr": -0.00222,
        "Np": 0.000213,
        "Nphi": -0.0001424,
        "Nvvv": 0.001492,
        "Nrrr": -0.00229,
        "Nvvr": -0.0424,
        "Nvrr": 0.00156,
        "Nvvphi": -0.019058,
        "Nvphiphi": -0.0053766,
        "Nrrphi": -0.0038592,
        "Nrphiphi": 0.0024195,
        "kk": 0.631,
        "epsilon": 0.921,
        "xR": -0.5,
        "wp": 0.184,
        "tau": 1.09,
        "xp": -0.526,
        "cpv": 0.0,
        "cpr": 0.0,
        "ga": 0.088,
        "cRr": -0.156,
        "cRrrr": -0.275,
        "cRrrv": 1.96,
        "cRX": 0.71,
        "aH": 0.237,
        "zR": 0.033,
        "xH": -0.48,
    }
    m11, m22 = m + mx, m + my
    m32, m42 = -my * ly, my * alphay
    m33, m44 = Ix + Jx, Iz + Jz
    detM = m22 * m33 * m44 - m32**2 * m44 - m42**2 * m33
    data |= {"m11": m11, "m22": m22, "m32": m32, "m42": m42}
    return data | {"m33": m33, "m44": m44, "detM": detM}


def _pipchenko(data: dict) -> dict:
    """Add the quantities that the three scripts by A. D. Pipchenko share.

    ``data`` holds the particulars of one ship.
    """
    L, B, Ta, Tf, i = (data[n] for n in ("L", "B", "Ta", "Tf", "i"))
    Tm = (Ta + Tf) / 2
    Ar0, Ardp, Ctv, hr = (data[n] for n in ("Ar0", "Ardp", "Ctv", "hr"))
    constant = mssConstants()
    psi1, psi2 = (Ta - Tf) / L, 0.0
    Cappa = 1 - 3 * data["Ac"] / (L * Tm * (20 - i)) + 0.054 * (psi1 + psi2) * L / Tm
    Xdp = (Ar0 + Ardp * np.sqrt(1 + Ctv)) / (Ar0 + Ardp * (1 + Ctv))
    Caryr = 2 * np.pi * data["cr"] / (1 + 2 * data["Ar"] / hr**2)
    Dp, Pitch, Z, Q = (data[n] for n in ("Dp", "Pitch", "Z", "Q"))
    P_Dp = Pitch / Dp
    Hc = data["Hc"]
    data.update(
        Tm=Tm,
        P_Dp=P_Dp,
        rho=constant.rho_water,
        g=constant.g,
        psi1=psi1,
        psi2=psi2,
        Cappa=Cappa,
        Ald=L * Tm * Cappa,
        Xdp=Xdp,
        Xe=2 * data["x"] * Xdp,
        Caryr=Caryr,
        Irm=data["Ir"] / L,
        Cwmw=(0.739 + 8.7 * Tm / L) * (1.611 * Cappa**2 - 2.873 * Cappa + 1.33),
        V=B * Tm * Hc * L,
        Kr=1.5962,
        Kp=((Q * Z) ** (1 / 3)) * (0.225 * np.sin(P_Dp) ** 2 + 0.098 * np.sin(P_Dp)),
    )
    return data


def dataSpirit() -> dict:
    """CSL Spirit, a self-unloading bulk carrier.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/shipModels/dataSpirit.m``:

     Ship's particulars data: CSL SPIRIT (Self-unloading Bulkcarrier)

    Original author: Aleksandr D. Pipchenko
    Date:      10th April 2007
    """
    data = {
        "L": 225.023,
        "B": 32.192,
        "Ta": 14.0,
        "Tf": 14.0,
        "i": 18,
        "Ac": 75.0,
        "Hc": 0.817,
        "Betta": 0.997,
        "x": 0.5,
        "Ar": 45.9,
        "Ar0": 10.0,
        "Ardp": 35.9,
        "hr": 8.98,
        "Ir": 131.8 * 0.8,
        "cr": 1.0,
        "k": 1.0,
        "Dp": 7.24,
        "Pitch": 5.185,
        "Z": 4,
        "Q": 0.499,
        "Ctv": 0.005,
        "Cbyb": 0.14,
        "c2": 0.63,
        "c3": 0.058,
        "m1": 0.055,
        "m3": 0.022,
        "m4": -0.005,
    }
    data = _pipchenko(data)
    L, B, Tm = data["L"], data["B"], data["Tm"]
    data |= {"L_B": L / B, "Tm_L": Tm / L, "T_B": Tm / B, "B_L": B / L}
    m2 = -np.log(1.023 * data["Cappa"]) / (11.6 * data["Cappa"] - 9.29)
    D = data["V"] * data["rho"]
    data.update(
        Phi=data["Hc"] / data["Betta"],
        Are=0.94 * data["Ar"],
        Cayr=data["k"] * data["Caryr"],
        m2=m2,
        Cbmb=2 * data["m1"] + m2,
        D=D,
        k11=0.02,
        k22=0.042,
        k66=0.032,
        Izz=0.05 * data["rho"] * data["B"] * data["Tm"] * data["Hc"] * data["L"] ** 3,
        Cx0=0.1050,
    )
    return data


def dataPretoria() -> dict:
    """Hanjin Pretoria, a container carrier.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/shipModels/dataPretoria.m``:

     Ship's particulars data: Hanjin Pretoria (Container Carrier)

    Original author: Aleksandr D. Pipchenko
    Date:      10th April 2007
    """
    data = {
        "L": 266.0,
        "B": 32.2,
        "Ta": 8.0,
        "Tf": 9.13,
        "i": 17,
        "Ac": 17 * 12.0,
        "Hc": 0.817,
        "Betta": 0.997,
        "x": 0.5,
        "Ar": 53.6,
        "Ar0": 10.0,
        "Ardp": 43.6,
        "hr": 10.0,
        "Ir": 132.6,
        "cr": 1.0,
        "k": 1.0,
        "Dp": 8.2,
        "Pitch": 8.331,
        "Z": 5,
        "Q": 0.6,
        "Ctv": 0.005,
        "Cbyb": 0.14,
        "c2": 0.63,
        "c3": 0.058,
        "m1": 0.055,
        "m3": 0.022,
        "m4": -0.005,
    }
    data = _pipchenko(data)
    data.update(
        Phi=data["Hc"] / data["Betta"],
        Are=0.94 * data["Ar"],
        Cayr=4 * data["k"] * data["Caryr"],
        m2=-0.02,
        D=data["V"] * data["rho"],
        k11=0.02,
        k22=0.042,
        k66=0.032,
        Izz=0.05 * data["rho"] * data["B"] * data["Tm"] * data["Hc"] * data["L"] ** 3,
        Cx0=0.0485,
    )
    return data


def dataCaptPlaush() -> dict:
    """Captain Plaushevskiy, a general cargo ship.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/shipModels/dataCaptPlaush.m``:

     Ship's particulars data: Captain Plaushevskiy (General Cargo)

    Original author: Aleksandr D. Pipchenko
    Date:      10th April 2007
    """
    data = {
        "L": 140.0,
        "B": 20.6,
        "Ta": 9.0,
        "Tf": 8.95,
        "i": 17,
        "Ac": 80.0,
        "Hc": 0.6886,
        "x": 0.5,
        "Ar": 17.0,
        "Ar0": 3.75,
        "Ardp": 13.25,
        "hr": 6.8,
        "Ir": 70.0,
        "cr": 1.0,
        "k": 1.0,
        "Dp": 5.3,
        "Pitch": 4.998,
        "Z": 4,
        "Q": 0.6,
        "Ctv": 0.005,
        "Cbyb": 0.0921,
        "c2": 0.6101,
        "c3": 0.064,
        "m1": 0.0565,
        "m3": 0.0206,
        "m4": 0.0134,
    }
    data = _pipchenko(data)
    D = 18321000.0
    data.update(
        Are=1.05 * data["Ar"],
        Cayr=4 * data["k"] * data["Caryr"],
        m2=0.0271,
        D=D,
        k11=0.08,
        k22=0.042,
        k66=0.032,
        Izz=0.05 * D * data["L"] ** 2,
        Cx0=0.0485,
    )
    return data


def forceRAO_navalvessel() -> dict:
    """Force RAOs of the naval vessel of ``navalvessel``, computed with VERES.

    ``Amp`` and ``Phase`` hold one (frequencies, directions, velocities) array
    per degree of freedom, at ``Freq`` (rad/s), ``Dir`` (rad) and ``Vel`` (m/s).

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/navalVesselRAOs/forceRAO_navalvessel.m``:

    Processed VERES data from file  input.re8

    MSS GNC is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).

    Copyright (C) 2004 Thor I. Fossen and Tristan Perez

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

    E-mail: contact@marinecontrol.org
    URL:    <http://www.marinecontrol.org>
    """
    path = _DATA / "forceRAO_navalvessel.mat"
    rao = loadmat(path, simplify_cells=True)["RAO"]
    return {name: rao[name] for name in ("Freq", "Dir", "Vel")} | {
        name: list(rao[name]) for name in ("Amp", "Phase")
    }
