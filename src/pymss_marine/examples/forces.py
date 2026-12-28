"""Propeller and wind-force examples of ``mssExamples``."""

import numpy as np

from ..library.constants import mssConstants
from ..library.modeling import wageningen
from ..library.wind import blendermann94, isherwood72


def exWageningen(PD: float = 1.4, AEAO: float = 0.65, z: int = 4) -> dict:
    """Thrust, torque and efficiency of a Wageningen B-series propeller."""
    rho = mssConstants().rho_water
    D = 5.0

    Ja = -0.5 + 0.01 * np.arange(231)
    KT, KQ = np.array([wageningen(J, PD, AEAO, z) for J in Ja]).T
    useful = (KT > 0) & (KQ > 0) & (Ja > 0)
    eta = np.zeros(Ja.size)
    eta[useful] = Ja[useful] / (2 * np.pi) * (KT[useful] / KQ[useful])

    KT_0 = wageningen(0, PD, AEAO, z)[0]
    n = 0.1 * np.arange(101)  # rps
    T = rho * D**4 * KT_0 * n * np.abs(n)

    Jdata = 0.01 * np.arange(161)
    KTdata, KQdata = np.array([wageningen(J, PD, AEAO, z) for J in Jdata]).T
    return {
        "Ja": Ja,
        "KT": KT,
        "KQ": KQ,
        "eta": eta,
        "n": n,
        "T": T,
        "Jdata": Jdata,
        "KTdata": KTdata,
        "KQdata": KQdata,
        "alpha": np.polyfit(Jdata, KTdata, 1),  # KT = alpha[0] * Ja + alpha[1]
        "beta": np.polyfit(Jdata, KQdata, 1),
        "PD": PD,
        "AEAO": AEAO,
        "z": z,
    }


def exWindForce(V_rw: float = 20) -> dict:
    """Wind coefficients of Blendermann (1994) and Isherwood (1972).

    Return them over wind angles of 0 to 180 degrees under the two names.
    """
    gamma_rw = np.deg2rad(np.arange(0, 181, 10.0))

    tau, CX, CY, CK, CN = blendermann94(
        gamma_rw, V_rw, AFw=160.7, ALw=434.8, sH=5.1, sL=1.48, Loa=55.0, vessel_no=13
    )
    first = {"tau_w": tau, "CX": CX, "CY": CY, "CK": CK, "CN": CN}

    tau, CX, CY, CN = isherwood72(
        gamma_rw,
        V_rw,
        Loa=100,
        B=30,
        ALw=900,
        AFw=300,
        A_SS=100,
        S=100,
        C=50,
        M=2,
    )
    second = {"tau_w": tau, "CX": CX, "CY": CY, "CK": 0 * CX, "CN": CN}
    return {"gamma_rw": gamma_rw, "blendermann94": first, "isherwood72": second}
