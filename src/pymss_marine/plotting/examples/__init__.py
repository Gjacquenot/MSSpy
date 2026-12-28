"""Matplotlib figures of the examples and demos, one ``plotEx*`` per ``ex*``.

Each function takes the output of the example with the same name (``plotKinDemo``,
``plotStabDemo`` and ``plotWaveDemo`` those of the demos) and draws the figures
of the MATLAB script. All of them have the arguments
``(data, basename=None, display=True)``: with ``basename``, figure ``n`` is
saved at 300 dpi as ``<basename>_fig<n>.png``, and ``display`` shows the
figures. They return the figures by their number.

Matplotlib is needed: ``pip install "pymss-marine[plot]"``.
"""

from .analysis import (
    plotExFFT,
    plotExLinspec,
    plotExMDS,
    plotExMSI,
    plotExNomoto,
    plotExResonance,
)
from .control import (
    plotExFeedback,
    plotExIntWindup,
    plotExKT,
    plotExLQFinHor,
    plotExQuadProg,
    plotExRefMod,
    plotExSMC,
    plotExSTA,
)
from .demos import (
    plotKinDemo,
    plotStabDemo,
    plotWaveDemo,
)
from .estimation import (
    plotExEKF,
    plotExEKFparamterEstimation,
    plotExINSwaveFilter,
    plotExKalmanWavefilterAutopilot,
    plotExKF,
    plotExOtterEKF,
    plotExPassiveObs,
    plotExPassiveWavefilterAutopilot,
    plotExPassiveWavefilterDP,
    plotExWaveFreqObserver,
)
from .forces import (
    plotExWageningen,
    plotExWindForce,
)
from .hydrostatics import (
    plotExLoadCondition,
    plotExPlotGM,
)
from .maneuvering import (
    plotExManeuveringModel,
    plotExPullout,
    plotExRRD1,
    plotExRRD2,
    plotExRRD3,
    plotExTurnCircle,
    plotExZigZag,
)
from .paths import (
    plotExHermiteWaypoints,
    plotExHybridPath,
    plotExPathGen,
    plotExSpline,
)
from .vehicle_control import (
    plotExMovingMass,
    plotExUSVgyrostab,
    plotExWOPC,
)
from .waves import (
    plotExPlotRAO,
    plotExWaveForceRAO,
    plotExWaveMotionRAO,
)

__all__ = [
    "plotExEKF",
    "plotExEKFparamterEstimation",
    "plotExFFT",
    "plotExFeedback",
    "plotExHermiteWaypoints",
    "plotExHybridPath",
    "plotExINSwaveFilter",
    "plotExIntWindup",
    "plotExKF",
    "plotExKT",
    "plotExKalmanWavefilterAutopilot",
    "plotExLQFinHor",
    "plotExLinspec",
    "plotExLoadCondition",
    "plotExMDS",
    "plotExMSI",
    "plotExManeuveringModel",
    "plotExMovingMass",
    "plotExNomoto",
    "plotExOtterEKF",
    "plotExPassiveObs",
    "plotExPassiveWavefilterAutopilot",
    "plotExPassiveWavefilterDP",
    "plotExPathGen",
    "plotExPlotGM",
    "plotExPlotRAO",
    "plotExPullout",
    "plotExQuadProg",
    "plotExRRD1",
    "plotExRRD2",
    "plotExRRD3",
    "plotExRefMod",
    "plotExResonance",
    "plotExSMC",
    "plotExSTA",
    "plotExSpline",
    "plotExTurnCircle",
    "plotExUSVgyrostab",
    "plotExWOPC",
    "plotExWageningen",
    "plotExWaveForceRAO",
    "plotExWaveFreqObserver",
    "plotExWaveMotionRAO",
    "plotExWindForce",
    "plotExZigZag",
    "plotKinDemo",
    "plotStabDemo",
    "plotWaveDemo",
]
