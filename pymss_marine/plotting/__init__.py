"""Matplotlib figures of the simulations, one ``plotSIM*`` per ``SIM*``.

Each function takes the output of the simulation with the same name and draws
the figures of the MATLAB script. All of them have the arguments
``(data, basename=None, display=True)``: with ``basename``, figure ``n`` is
saved at 300 dpi as ``<basename>_fig<n>.png``, and ``display`` shows the
figures. They return the figures by their MATLAB figure number.

Matplotlib is needed: ``pip install "pymss-marine[plot]"``.
"""

from .auv import plotSIMdsrv, plotSIMlauvMarie, plotSIMnpsauv, plotSIMremus100
from .hydrovessel import plotSIMhydroVessel
from .ins import (
    plotSIMaidedINSeuler,
    plotSIMaidedINSheave,
    plotSIMaidedINSquat,
    plotSIMquatMEKF,
    plotSIMquatObserver,
)
from .rov import plotSIMblueROV2, plotSIMblueROV2Heavy
from .ship import (
    plotSIMclarke83,
    plotSIMcontainer,
    plotSIMfrigate,
    plotSIMmariner,
    plotSIMnavalvessel,
    plotSIMnorthernClipper,
    plotSIMosv,
    plotSIMsemisub,
    plotSIMtanker,
    plotSIMzeefakkel,
)
from .snake import plotSIMeelume
from .uav import plotSIMskywalkerX8
from .usv import plotSIMotter, plotSIMsurveyUSV

__all__ = [
    "plotSIMaidedINSeuler",
    "plotSIMaidedINSheave",
    "plotSIMaidedINSquat",
    "plotSIMblueROV2",
    "plotSIMblueROV2Heavy",
    "plotSIMclarke83",
    "plotSIMcontainer",
    "plotSIMdsrv",
    "plotSIMeelume",
    "plotSIMfrigate",
    "plotSIMhydroVessel",
    "plotSIMlauvMarie",
    "plotSIMmariner",
    "plotSIMnavalvessel",
    "plotSIMnorthernClipper",
    "plotSIMnpsauv",
    "plotSIMosv",
    "plotSIMotter",
    "plotSIMquatMEKF",
    "plotSIMquatObserver",
    "plotSIMremus100",
    "plotSIMsemisub",
    "plotSIMskywalkerX8",
    "plotSIMsurveyUSV",
    "plotSIMtanker",
    "plotSIMzeefakkel",
]
