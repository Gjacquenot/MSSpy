"""The setup window of ``SIMhydroVessel``, ported from ``guiSIMhydroVessel.m``.

Tkinter, of the standard library, draws the window and Matplotlib the figures.
"""

import contextlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .._matlab import mat2str, number
from .check import checkHydroVessel
from .config import hydroVesselConfig
from .geometry import plotVesselGeometry
from .plots import plotHydroVesselData
from .vessels import DATA, loadVessel, resolveHydroVesselFile

RunSimulation = Callable[[dict, dict], object]

_TITLE = "Hydrodynamic vessel simulation"
_SPECTRA = ("Modified PM", "JONSWAP", "Torsethaugen")
_CONTROLLERS = {
    "DP control system": "DPsystem",
    "Heading autopilot": "headingAutopilot",
}
# The damping of underwater vehicles also covers heave
_DAMPING = {
    True: (("T_1236", "surge sway heave yaw"), ("delta_zeta_45", "roll pitch")),
    False: (("T_126", "surge sway yaw"), ("delta_zeta_345", "heave roll pitch")),
}
_REQUIRED = ("main", "MRB", "A", "B", "C", "forceRAO", "freqs", "headings")
_REQUIRED += ("velocities", "hydrodynamic_reference")

# Each box of the window: its setting in the configuration, the name that the
# error messages use, how many values it holds and which of them are angles,
# shown in degrees.
_BOXES = {
    "Hs": (("environment", "Hs"), "Hs", 1, ()),
    "w0": (("environment", "w0"), "w0", 1, ()),
    "beta_wave": (("environment", "beta_wave"), "wave direction", 1, (0,)),
    "Vc": (("environment", "Vc"), "Vc", 1, ()),
    "betaVc": (("environment", "betaVc"), "current direction", 1, (0,)),
    "numFreqIntervals": (
        ("environment", "numFreqIntervals"),
        "frequency intervals",
        1,
        (),
    ),
    "numDirections": (("environment", "numDirections"), "wave directions", 1, ()),
    "T_final": (("simulation", "T_final"), "simulation time", 1, ()),
    "h": (("simulation", "h"), "integration step", 1, ()),
    "setpointChangeTime": (
        ("control", "setpointChangeTime"),
        "setpoint change time",
        1,
        (),
    ),
    "eta": (("initial", "eta"), "initial eta", 6, (3, 4, 5)),
    "nu": (("initial", "nu"), "initial nu", 6, ()),
    "eta_ref": (("control", "dp", "eta_ref"), "initial DP reference", 3, (2,)),
    "eta_ref_after": (
        ("control", "dp", "eta_ref_after"),
        "DP reference after change",
        3,
        (2,),
    ),
    "dp_wn": (("control", "dp", "wn"), "DP wn", 3, ()),
    "dp_zeta": (("control", "dp", "zeta"), "DP zeta", 3, ()),
    "T_f": (("control", "dp", "T_f"), "DP filter time", 1, ()),
    "psi_ref": (
        ("control", "heading", "psi_ref"),
        "initial heading reference",
        1,
        (0,),
    ),
    "psi_ref_after": (
        ("control", "heading", "psi_ref_after"),
        "heading reference after change",
        1,
        (0,),
    ),
    "r_max": (("control", "heading", "r_max"), "maximum yaw rate", 1, (0,)),
    "heading_wn": (
        ("control", "heading", "wn"),
        "heading natural frequency",
        1,
        (),
    ),
    "heading_zeta": (
        ("control", "heading", "zeta"),
        "heading damping ratio",
        1,
        (),
    ),
    "tauX": (("control", "heading", "tauX"), "constant surge force", 1, ()),
}


def _boxes(cfg: Mapping) -> dict:
    """``_BOXES``, with the damping settings that ``cfg`` has."""
    underwater = "T_1236" in cfg["damping"]
    (T, _), (delta, _) = _DAMPING[underwater]
    return _BOXES | {
        "aperiodic": (("damping", T), T, 4 if underwater else 3, ()),
        "delta_zeta": (("damping", delta), delta, 2 if underwater else 3, ()),
        "nonlinear": (("damping", "nonlinear_456"), "nonlinear kappa_456", 3, ()),
    }


def _texts(cfg: Mapping) -> dict:
    """What the boxes show for the configuration ``cfg``."""
    texts = {}
    for box, (path, _, size, angles) in _boxes(cfg).items():
        value = cfg
        for key in path:
            value = value[key]
        value = np.array(value, dtype=float).reshape(-1)
        value[list(angles)] = np.rad2deg(value[list(angles)])
        texts[box] = number(value[0], 12) if size == 1 else mat2str(value, 12)
    return texts


def _read(text: str, name: str, size: int) -> np.ndarray:
    """The ``size`` numbers typed in a box, as a vector."""
    words = re.sub(r"[\[\],;]", " ", text).split()
    try:
        value = np.array([float(word) for word in words])
    except ValueError:
        value = np.empty(0)
    if value.size != size or not np.all(np.isfinite(value)):
        what = "a finite scalar" if size == 1 else f"{size} finite values"
        raise ValueError(f"{name} must be {what}")
    return value


def _configuration(
    matFile: str | Path,
    texts: Mapping,
    spectrumType: str,
    spreadingFlag: bool,
    mode: str,
) -> dict:
    """The configuration that the boxes describe, validated."""
    cfg = hydroVesselConfig(matFile, True)
    cfg["environment"]["spectrumType"] = spectrumType
    cfg["environment"]["spreadingFlag"] = bool(spreadingFlag)
    cfg["control"]["mode"] = mode
    for box, (path, name, size, angles) in _boxes(cfg).items():
        value = _read(texts[box], name, size)
        value[list(angles)] = np.deg2rad(value[list(angles)])
        section = cfg
        for key in path[:-1]:
            section = section[key]
        section[path[-1]] = float(value[0]) if size == 1 else value
    _validate(cfg)
    for key in ("numFreqIntervals", "numDirections"):
        cfg["environment"][key] = int(cfg["environment"][key])
    return cfg


def _validate(cfg: Mapping) -> None:
    """Refuse settings that ``SIMhydroVessel`` cannot simulate."""
    simulation, environment = cfg["simulation"], cfg["environment"]
    dp, heading = cfg["control"]["dp"], cfg["control"]["heading"]
    damping = cfg["damping"]
    (T, _), (delta, _) = _DAMPING["T_1236" in damping]
    intervals = environment["numFreqIntervals"]
    directions = environment["numDirections"]
    rules = (
        (
            not 0 < simulation["h"] <= 0.1,
            "The integration step h must be positive and no greater than 0.1 s.",
        ),
        (simulation["T_final"] <= 0, "The simulation time must be positive."),
        (
            cfg["control"]["setpointChangeTime"] < 0,
            "The setpoint change time cannot be negative.",
        ),
        (
            environment["Hs"] <= 0 or environment["w0"] <= 0,
            "Hs and w0 must be positive.",
        ),
        (environment["Vc"] < 0, "The current speed cannot be negative."),
        (
            intervals <= 50 or intervals != round(intervals),
            "The number of frequency intervals must be an integer above 50.",
        ),
        (
            directions <= 15 or directions != round(directions),
            "The number of wave directions must be an integer above 15.",
        ),
        (
            np.any(dp["wn"] <= 0) or np.any(dp["zeta"] < 0) or dp["T_f"] <= 0,
            "The DP tuning parameters must be nonnegative, with wn and T_f positive.",
        ),
        (
            heading["r_max"] <= 0 or heading["wn"] <= 0 or heading["zeta"] < 0,
            "The heading-controller parameters are invalid.",
        ),
        (
            np.any(damping[T] <= 0)
            or np.any(damping[delta] < 0)
            or np.any(damping["nonlinear_456"] < 0),
            "Time constants must be positive; damping increments and nonlinear "
            "damping factors must be nonnegative.",
        ),
    )
    for broken, message in rules:
        if broken:
            raise ValueError(message)


def _capytaineCaseExport(configPath: str | Path) -> tuple[Path, str]:
    """The vessel file that MSS-Capytaine writes for a case, and the case name."""
    configPath = Path(configPath)
    config = json.loads(configPath.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The MSS-Capytaine configuration must be a JSON object.")
    body = config.get("body_name")
    if "output_filename" in config:
        matName = config["output_filename"]
    elif isinstance(body, str) and body.strip():
        matName = f"{body}.mat"
    else:
        raise ValueError("The case JSON must specify output_filename or body_name.")
    if (
        not isinstance(matName, str)
        or len(matName) < 5
        or not matName.lower().endswith(".mat")
        or "/" in matName
        or "\\" in matName
    ):
        raise ValueError("output_filename must be a MAT-file name in the case folder.")
    return configPath.parent / matName, configPath.resolve().parent.name


def _loadHydroVesselFile(matPath: str | Path) -> dict:
    """Load a vessel file and check that it has what the simulation needs."""
    path = resolveHydroVesselFile(matPath)
    try:
        vessel = loadVessel(path)
    except (KeyError, TypeError):  # no vessel, or not a structure
        vessel = None
    if not isinstance(vessel, dict):
        raise ValueError(f"{path} does not contain a vessel structure.")
    missing = [name for name in _REQUIRED if name not in vessel]
    if missing:
        raise ValueError(f"{path} is missing vessel field(s): {', '.join(missing)}.")
    return vessel


@contextlib.contextmanager
def _interactive() -> Any:
    """Let ``plt.show`` return at once: the window runs the event loop."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # the plot functions say what to install
        yield
        return
    with plt.ion():
        yield


def _close(plotFigures: Mapping) -> None:
    """Close the figure windows of an earlier plot."""
    if plotFigures:
        import matplotlib.pyplot as plt

        for figure in plotFigures.values():
            plt.close(figure)


def _default_run() -> RunSimulation:
    """``runCase`` of ``SIMhydroVessel.m``, which reuses its figure windows."""
    from ..craft.hydrovessel_sim import runCase  # craft builds on hydro

    plotFigures: dict = {}

    def run(vessel: dict, cfg: dict) -> None:
        nonlocal plotFigures
        plotFigures = runCase(vessel, cfg, plotFigures)

    return run


class _SetupWindow:
    """The window: the choice of a vessel, its settings and the buttons."""

    def __init__(self, runSimulation: RunSimulation) -> None:
        try:
            import tkinter as tk
            from tkinter import filedialog, messagebox, ttk
        except ImportError as error:
            message = "The window needs Tkinter, such as the package python3-tk"
            raise ImportError(message) from error
        with contextlib.suppress(ImportError):  # figures in Tk windows too
            import matplotlib

            matplotlib.use("TkAgg")
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox = filedialog, messagebox
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            raise RuntimeError(f"Cannot open a window: {error}") from error
        self.runSimulation = runSimulation
        self.selectedMatFile = ""
        self.selectedConfigFile = ""  # an MSS-Capytaine case, for its geometry
        self.start = DATA
        self.hydroFigures: dict = {}
        self.geometryFigures: dict = {}
        self.closed = False
        self.texts = {
            box: tk.StringVar(self.root)
            for box in (*_BOXES, "aperiodic", "delta_zeta", "nonlinear")
        }
        self.spectrum = tk.StringVar(self.root)
        self.spreading = tk.BooleanVar(self.root)
        self.controller = tk.StringVar(self.root)
        self.status = tk.StringVar(
            self.root,
            "Open an MSS-Capytaine config.json\nor a standalone vessel MAT-file.",
        )
        self.raoUpdate = tk.StringVar(self.root)
        self.aperiodicText = tk.StringVar(self.root, "T_126 [s]: [surge sway yaw]")
        self.deltaText = tk.StringVar(self.root, "delta_zeta_345: [heave roll pitch]")
        self.settings: list = []  # the widgets that need a vessel
        self.root.title(_TITLE)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._vessel_panel()
        self._environment_panel()
        self._simulation_panel()
        self._damping_panel()
        self._control_panel()
        self._enable(False)

    # Layout

    def _panel(self, parent: Any, title: str, **place: Any) -> Any:
        panel = self.ttk.LabelFrame(parent, text=title, padding=8)
        panel.grid(sticky="nsew", padx=4, pady=4, **place)
        return panel

    def _box(self, parent: Any, row: int, label: str, box: str) -> None:
        self.ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        entry = self.ttk.Entry(parent, textvariable=self.texts[box], width=18)
        entry.grid(row=row, column=1, sticky="e", padx=(8, 0), pady=1)
        self.settings.append(entry)

    def _note(self, parent: Any, row: int, **label: Any) -> None:
        self.ttk.Label(parent, **label).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(0, 3)
        )

    def _choice(self, parent: Any, variable: Any, values: tuple) -> Any:
        choice = self.ttk.Combobox(
            parent, textvariable=variable, values=values, width=18
        )
        self.settings.append(choice)
        return choice

    def _vessel_panel(self) -> None:
        panel = self._panel(self.root, "Vessel data", row=0, column=0)

        def button(
            text: str, command: Callable[[], None], row: int, column: int, span: int = 1
        ) -> Any:
            widget = self.ttk.Button(panel, text=text, command=command)
            widget.grid(
                row=row,
                column=column,
                columnspan=span,
                sticky="ew",
                padx=2,
                pady=2,
            )
            return widget

        self.buttonLoad = button("Open vessel...", self.browse, 0, 0, 3)
        self.ttk.Label(panel, textvariable=self.status, wraplength=300).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=4
        )
        self.buttonGeometry = button("View geometry", self.viewGeometry, 2, 0)
        self.buttonHydrodynamics = button("Plot hydrodynamics", self.plot, 2, 1, 2)
        self.buttonCheck = button("Check MAT-file", self.check, 3, 0)
        self.buttonRun = button("Run simulation", self.run, 3, 1)
        button("Close", self.close, 3, 2)

    def _environment_panel(self) -> None:
        panel = self._panel(self.root, "Environment", row=1, column=0, rowspan=2)
        self.ttk.Label(panel, text="Wave spectrum").grid(row=0, column=0, sticky="w")
        self._choice(panel, self.spectrum, _SPECTRA).grid(row=0, column=1, sticky="e")
        spreading = self.ttk.Checkbutton(
            panel, text="Enable directional spreading", variable=self.spreading
        )
        spreading.grid(row=1, column=0, columnspan=2, sticky="w")
        self.settings.append(spreading)
        for row, (label, box) in enumerate(
            (
                ("Significant wave height Hs (m)", "Hs"),
                ("Peak frequency w0 (rad/s)", "w0"),
                ("Wave direction (deg)", "beta_wave"),
                ("Current speed Vc (m/s)", "Vc"),
                ("Current direction (deg)", "betaVc"),
                ("Frequency intervals (> 50)", "numFreqIntervals"),
                ("Wave directions (> 15)", "numDirections"),
            ),
            start=2,
        ):
            self._box(panel, row, label, box)

    def _simulation_panel(self) -> None:
        panel = self._panel(
            self.root, "Simulation and initial state", row=0, column=1, rowspan=2
        )
        self._box(panel, 0, "Simulation time (s)", "T_final")
        self._box(panel, 1, "Integration step h (s)", "h")
        self._note(panel, 2, textvariable=self.raoUpdate)
        self._box(panel, 3, "Setpoint change time (s)", "setpointChangeTime")
        self._box(panel, 4, "eta = [xn yn zn phi theta psi]", "eta")
        self._note(panel, 5, text="Positions in m, angles in deg")
        self._box(panel, 6, "nu = [u v w p q r]", "nu")
        self._note(panel, 7, text="Linear velocities in m/s, angular rates in rad/s")

    def _damping_panel(self) -> None:
        panel = self._panel(self.root, "Viscous damping", row=0, column=2, rowspan=2)
        self._box(panel, 0, "Aperiodic damping", "aperiodic")
        self._note(panel, 1, textvariable=self.aperiodicText)
        self._box(panel, 2, "Damping ratio increase", "delta_zeta")
        self._note(panel, 3, textvariable=self.deltaText)
        self._box(panel, 4, "Quadratic damping factors", "nonlinear")
        self._note(panel, 5, text="kappa_456: [roll pitch yaw]")

    def _control_panel(self) -> None:
        panel = self._panel(self.root, "Control system", row=2, column=1, columnspan=2)
        self.ttk.Label(panel, text="Controller").grid(row=0, column=0, sticky="w")
        self._choice(panel, self.controller, tuple(_CONTROLLERS)).grid(
            row=0, column=0, sticky="w", padx=90
        )
        dp = self._panel(panel, "Dynamic positioning", row=1, column=0)
        self._box(dp, 0, "Initial eta_ref [x y psi]", "eta_ref")
        self._box(dp, 1, "After change [x y psi]", "eta_ref_after")
        self._note(dp, 2, text="Positions in m, heading in deg")
        self._box(dp, 3, "wn [x y psi] (rad/s)", "dp_wn")
        self._box(dp, 4, "zeta [x y psi]", "dp_zeta")
        self._box(dp, 5, "Setpoint filter T_f (s)", "T_f")
        heading = self._panel(panel, "Heading autopilot", row=1, column=1)
        self._box(heading, 0, "Initial heading (deg)", "psi_ref")
        self._box(heading, 1, "Heading after change (deg)", "psi_ref_after")
        self._box(heading, 2, "Maximum yaw rate (deg/s)", "r_max")
        self._box(heading, 3, "Natural frequency (rad/s)", "heading_wn")
        self._box(heading, 4, "Relative damping ratio", "heading_zeta")
        self._box(heading, 5, "Constant surge force (N)", "tauX")

    def _enable(self, enabled: bool) -> None:
        """Enable what needs a vessel or a case, if one is selected."""
        geometry = enabled and bool(self.selectedConfigFile)
        self.buttonGeometry.configure(state="normal" if geometry else "disabled")
        enabled = enabled and bool(self.selectedMatFile)
        for widget in self.settings:
            choice = isinstance(widget, self.ttk.Combobox)
            state = ("readonly" if choice else "normal") if enabled else "disabled"
            widget.configure(state=state)
        for widget in (self.buttonCheck, self.buttonHydrodynamics, self.buttonRun):
            widget.configure(state="normal" if enabled else "disabled")

    def _error(self, title: str, error: Exception) -> None:
        self.messagebox.showerror(title, str(error), parent=self.root)

    # What the buttons do

    def browse(self) -> None:
        selection = self.filedialog.askopenfilename(
            parent=self.root,
            title="Open vessel",
            initialdir=str(self.start),
            filetypes=[
                ("Vessel data", "*.json *.mat"),
                ("MSS-Capytaine case", "*.json"),
                ("Vessel MAT-file", "*.mat"),
            ],
        )
        if selection:  # empty, or an empty tuple, when cancelled
            self.open(selection)

    def open(self, selection: str | Path) -> None:
        """Select a case JSON or a vessel file and show its default settings."""
        selection = Path(selection)
        try:
            extension = selection.suffix.lower()
            if extension == ".json":
                matPath, label = _capytaineCaseExport(selection)
            elif extension == ".mat":
                matPath, label = selection, selection.name
            else:
                raise ValueError(
                    "Select an MSS-Capytaine JSON file or an MSS vessel MAT-file."
                )
            if extension == ".json" and not matPath.is_file():
                status = f"{label}\nExport missing. Run MSS-Capytaine for this case."
                matFile = ""
            else:
                _loadHydroVesselFile(matPath)
                self._populate(hydroVesselConfig(matPath, True))
                status = f"{label}\nMAT-file: {matPath.name}"
                matFile = str(matPath)
        except Exception as error:  # whatever the file holds, say what is wrong
            self._error("Unable to load vessel", error)
            return
        self.selectedMatFile = matFile
        self.selectedConfigFile = str(selection) if extension == ".json" else ""
        self.start = selection.parent
        self.root.title(f"{_TITLE} - {label}")
        self.status.set(status)
        self._enable(True)

    def _populate(self, cfg: Mapping) -> None:
        for box, text in _texts(cfg).items():
            self.texts[box].set(text)
        spectrum = cfg["environment"]["spectrumType"]
        self.spectrum.set(spectrum if spectrum in _SPECTRA else _SPECTRA[0])
        self.spreading.set(bool(cfg["environment"]["spreadingFlag"]))
        self.raoUpdate.set(f"RAO update period {cfg['RAO_update_period']:g} s")
        mode = cfg["control"]["mode"]
        labels = [label for label, name in _CONTROLLERS.items() if name == mode]
        self.controller.set(labels[0] if labels else next(iter(_CONTROLLERS)))
        (T, dofs), (delta, angles) = _DAMPING["T_1236" in cfg["damping"]]
        self.aperiodicText.set(f"{T} [s]: [{dofs}]")
        self.deltaText.set(f"{delta}: [{angles}]")

    def viewGeometry(self) -> None:
        try:
            _close(self.geometryFigures)
            with _interactive():
                self.geometryFigures = plotVesselGeometry(self.selectedConfigFile)
        except Exception as error:
            self._error("Unable to view hull geometry", error)

    def plot(self) -> None:
        try:
            _, vessel, hasForceRAO = checkHydroVessel(self.selectedMatFile)
            _close(self.hydroFigures)
            with _interactive():
                self.hydroFigures = plotHydroVesselData(vessel, hasForceRAO)
        except Exception as error:
            self._error("Unable to plot hydrodynamics", error)

    def check(self) -> None:
        try:
            summary = checkHydroVessel(self.selectedMatFile).summary
        except Exception as error:
            self._error("Unable to check vessel", error)
            return
        self.messagebox.showinfo(
            "Vessel MAT-file check", "\n\n".join(summary), parent=self.root
        )

    def run(self) -> None:
        try:
            matFile = self.selectedMatFile
            cfg = _configuration(
                matFile,
                {box: text.get() for box, text in self.texts.items()},
                self.spectrum.get(),
                self.spreading.get(),
                _CONTROLLERS[self.controller.get()],
            )
            vessel = _loadHydroVesselFile(matFile)
            vessel["matFile"] = matFile
            for key, value in zip(
                ("kappa_4", "kappa_5", "kappa_6"),
                cfg["damping"]["nonlinear_456"],
                strict=True,
            ):
                vessel[key] = value
        except Exception as error:
            self._error("Invalid configuration", error)
            return
        self.buttonLoad.configure(state="disabled")
        self._enable(False)
        self.buttonRun.configure(text="Running...")
        self.root.update()
        try:
            with _interactive():
                self.runSimulation(vessel, cfg)
        except Exception as error:
            if not self.closed:
                self._error("Simulation failed", error)
        finally:
            if not self.closed:
                self.root.update()  # drop the clicks made while it ran
            if not self.closed:
                self.buttonLoad.configure(state="normal")
                self.buttonRun.configure(text="Run simulation")
                self._enable(True)

    def close(self) -> None:
        """Close the window. The figure windows stay open."""
        self.closed = True
        self.root.destroy()


def guiSIMhydroVessel(runSimulation: RunSimulation | None = None) -> None:
    """Open the hydrodynamic vessel setup window.

    "Run simulation" calls ``runSimulation(vessel, cfg)`` with the vessel and the
    settings of the window, by default to simulate and plot as ``SIMhydroVessel``
    of MATLAB does. The window stays open, so another run can use the same or
    changed settings. The call returns when the window and the figures are
    closed. The settings start from the generic defaults of
    ``hydroVesselConfig``, not from the preset of the vessel.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/guiSIMhydroVessel.m``:

    guiSIMhydroVessel(runSimulation) opens the hydrodynamic vessel setup.
    Run simulation passes the vessel and the edited settings to the callback.
    The setup stays open so another run can use the same or revised settings.

    Original author: Thor I. Fossen
    Date:      2026-10-04
    Revisions:
      2026-10-04 Added user-facing controller names while preserving the
                 internal DPsystem and headingAutopilot mode flags.
      2026-10-07 Added loading of custom MSS-compatible vessel MAT-files.
      2026-10-24 Emphasize custom model testing; keep demonstration/imported
                 cases and use SIMlauvMarie for the dedicated LAUV model.
      2026-12-03 Open an MSS-Capytaine case or a standalone MAT-file.
    """
    window = _SetupWindow(runSimulation or _default_run())
    window.root.mainloop()
