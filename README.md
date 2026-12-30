# msspy: Marine Systems Simulator in Python

`msspy` is a Python library to **create and simulate the dynamic behavior of
marine systems**: ships, offshore vessels, underwater vehicles, surface craft,
an unmanned aircraft and a snake robot, with their guidance, navigation and
control. It comes with ready-made simulations, examples and demos.

It is an **unofficial** port of the
[Marine Systems Simulator (MSS)](https://github.com/cybergalactic/MSS), a
MATLAB/Octave library by Thor I. Fossen. This project is not affiliated with or
endorsed by the MSS author. MATLAB and Octave are not needed to use it.

`msspy` is both the distribution and the import name. This port is not on PyPI,
and the `msspy` package found there does not contain it: install from source.

## Table of Contents

- [What the repository contains](#what-the-repository-contains)
- [Getting started](#getting-started)
  - [Install](#install)
    - [Remove the virtual environment](#remove-the-virtual-environment)
  - [Get help: the entry points](#get-help-the-entry-points)
  - [Run a first demo](#run-a-first-demo)
- [MSSpy library](#msspy-library)
  - [The library](#the-library)
    - [Data and small tools](#data-and-small-tools)
  - [Simulations](#simulations)
    - [Choose a simulation](#choose-a-simulation)
    - [Run a simulation from CLI](#run-a-simulation-from-cli)
    - [Run a simulation from Python API](#run-a-simulation-from-python-api)
  - [Examples](#examples)
  - [Demos](#demos)
- [Differences from MATLAB](#differences-from-matlab)
- [Development](#development)
  - [Install from source](#install-from-source)
  - [Code quality](#code-quality)
  - [Layout](#layout)
  - [Porting a function](#porting-a-function)
  - [Following upstream](#following-upstream)
- [Status of the port](#status-of-the-port)
- [License](#license)

## What the repository contains

| Part | Content | Entry point |
|---|---|---|
| [Library](#the-library) | models of ships, a semisubmersible, AUVs, ROVs, USVs, a UAV and a snake robot; kinematics, modeling and numerical integration; waves, wind and ocean currents; guidance and control; inertial navigation and attitude estimation; hydrodynamic data of vessels and identification of their radiation models | `import msspy` |
| [Simulations](#simulations) | 26 closed-loop simulations, with their figures | `msspy SIMname` |
| [Examples](#examples) | 53 short programs, each on one method | `msspy exName` |
| [Demos](#demos) | 6 demonstrations: kinematics, maneuvers, stability, waves and radiation models | `msspy KinDemo`, ... |

The [MSSpy Quick Reference](MSSpy%20Quick%20Reference.md) lists the functions by
topic, with their imports, as the
[MSS Quick Reference](https://github.com/cybergalactic/MSS/blob/master/MSS%20Quick%20Reference.md) does for MATLAB.

## Getting started

### Install

Python 3.11 or later is needed. MATLAB, Octave and the MSS submodule are not.

```bash
git clone https://github.com/Gjacquenot/MSSpy.git
cd MSSpy
python3 -m venv .venv       # Windows: py -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[plot]"
```

This installs the package in a virtual environment, the folder `.venv` inside
`MSSpy`. In a new terminal, run the `activate` line again before using `msspy`.

#### Remove the virtual environment

From the `MSSpy` folder:

```bash
deactivate      # leave the environment
rm -rf .venv    # Windows: rmdir /s /q .venv (PowerShell: Remove-Item -Recurse -Force .venv)
```

This removes the `msspy` command and everything `pip` installed in `.venv`. The
cloned files stay, so you can create the environment again with the steps above.

### Get help: the entry points

The installation adds the `msspy` command. `python -m msspy` does the same, so
use it if your shell does not find `msspy`.

| Entry point | What it does |
|---|---|
| `msspy` | list the simulations, examples and demos, each with a short description |
| `msspy NAME` | run one of them |
| `msspy NAME --help` | describe it, and each option with its meaning, unit and default |
| `msspy guiSIMhydroVessel` | open the [setup window](#run-a-simulation-from-cli) of `SIMhydroVessel` |
| `python -m msspy.craft.auv_sim SIMname` | run a simulation from the module that defines it |

Start with the list, then ask for the help of one program:

```bash
msspy
```

```bash
msspy SIMremus100 --help
```

The names tell what they are: `SIMname` is one of the [simulations](#simulations),
`exName` one of the [examples](#examples), and the rest are the [demos](#demos).

In Python, `help` describes a function, its arguments and what it returns:

```python
from msspy.craft.auv_sim import SIMremus100

help(SIMremus100)
```

It ends with "MATLAB documentation", the header of the MSS file that the function
is ported from: its description, references, original author and revisions. It
is written for MATLAB, so its calls and argument names can differ from those of
Python. `--help` leaves it out.

### Run a first demo

To check the installation, simulate the REMUS 100 AUV in waves and ocean
currents. The run takes about a minute and opens 10 figures:

```bash
msspy SIMremus100
```

Without a screen, save them instead, as `out/remus100_fig1.png` and so on:

```bash
msspy SIMremus100 --basename out/remus100 --no-display
```

The other [simulations](#simulations), the [examples](#examples) and the
[demos](#demos) are run in the same way.

## MSSpy library

### The library

| Package | Content |
|---|---|
| [`msspy.craft`](msspy/craft) | models of the vehicles ([`msspy.craft.auv`](msspy/craft/auv.py), [`msspy.craft.ship`](msspy/craft/ship.py), ...), their simulations with their figures ([`msspy.craft.auv_sim`](msspy/craft/auv_sim.py), [`msspy.craft.ship_sim`](msspy/craft/ship_sim.py), ...) and the command line |
| [`msspy.library`](msspy/library) | kinematics, rigid-body and added-mass modeling, numerical integration, filters, waves, wind and ocean currents, maneuvering, and the helpers of the figures ([`msspy.library.plotting`](msspy/library/plotting.py)) |
| [`msspy.gnc`](msspy/gnc) | guidance, control, reference models, paths, control allocation |
| [`msspy.ins`](msspy/ins) | inertial navigation and attitude estimation |
| [`msspy.hydro`](msspy/hydro) | hydrodynamic data of vessels and their plots, WAMIT geometry files, state-space models |
| [`msspy.fdi`](msspy/fdi) | identification of radiation models from frequency-domain data |

To create a simulation, take a vehicle model, which returns the time derivative
of its state, and integrate it. Here the REMUS 100 AUV turns for a minute with
its rudder at 10 degrees:

```python
import numpy as np

from msspy.craft.auv import remus100
from msspy.library.numerical_methods import rk4

h = 0.05  # time step (s)
x = np.zeros(12)  # velocities, then position and Euler angles
x[0] = 1.0  # surge speed (m/s)
ui = [np.deg2rad(10), 0.0, 1000.0]  # rudder and stern plane (rad), propeller (rpm)

states = []
for _ in range(int(60 / h)):
    x = rk4(lambda x: remus100(x, ui)[0], h, x)
    states.append(x)

north, east, down = np.array(states)[:, 6:9].T
```

Guidance laws and controllers go in the same loop. Those with an internal state
are objects to create once, such as this line-of-sight guidance law:

```python
from msspy.gnc.guidance import LOSchi, Waypoints

waypoints = Waypoints(x=[0, 50, 100], y=[0, 0, 40])
guidance = LOSchi()
chi_ref, y_e = guidance(2.0, 1.0, 20.0, 10.0, waypoints)
```

#### Data and small tools

| Module | Functions |
|---|---|
| [`msspy.craft.ship_data`](msspy/craft/ship_data.py) | `dataCaptPlaush`, `dataContainer`, `dataPretoria`, `dataSpirit`, `forceRAO_navalvessel` |
| [`msspy.hydro.wamit_config`](msspy/hydro/wamit_config.py) | `config_parameters("fpso")`, `("semisub")`, `("tanker")` |
| [`msspy.gnc.nomoto`](msspy/gnc/nomoto.py) | `nomoto` |
| [`msspy.library.wave_response`](msspy/library/wave_response.py) | `waveresponse345` |
| [`msspy.hydro.plots`](msspy/hydro/plots.py) | `plotHydroVesselData`, `plotRAO`, `plotTF`, `plotWD`, `plotABC`, `plotAB_eq`, `plotBv`, `plotAterms`, `plot_speedterms` |
| [`msspy.hydro.geometry`](msspy/hydro/geometry.py) | `plotVesselGeometry`, `readVesselGeometry`, `readCapytaineMesh`, for the cases of [MSS-Capytaine](https://github.com/cybergalactic/MSS-Capytaine) |
| [`msspy.hydro.gdf`](msspy/hydro/gdf.py) | `gdf2body`, `gdf_edit`, `gdf_waterline`, `plot_wamitgdf`, `plot_wamitidf`, `plot_tecplot`, `plot_panel` |

The plot functions of hydrodynamic data take a vessel. This draws the force RAOs,
the added mass, the damping and the wave drift of the tanker:

```python
from msspy.hydro.plots import plotHydroVesselData
from msspy.hydro.vessels import loadVessel

figures = plotHydroVesselData(loadVessel("tanker.mat"), basename="out/tanker")
```

### Simulations

The 26 `SIM*` simulation scripts of MSS are available as functions of the same
name. Those of vehicles are grouped by type of vehicle, in the `*_sim.py` modules
of [`msspy.craft`](msspy/craft), and those of navigation are in
[`msspy.ins.sim`](msspy/ins/sim.py). To run one and draw the figures of the
MATLAB script with Matplotlib, type `msspy SIMname`.

#### Choose a simulation

The run time is that of the default settings, measured on one cloud machine.
Each name links to the module that defines it.

**Ships and offshore vessels**

| Name | Simulation | Figures | Run time |
|---|---|---|---|
| [`SIMclarke83`](msspy/craft/ship_sim.py) | PD heading control of the Clarke (1983) ship model | 2 | a few s |
| [`SIMcontainer`](msspy/craft/ship_sim.py) | Heading control of the nonlinear and linear container ship | 2 | a few s |
| [`SIMfrigate`](msspy/craft/ship_sim.py) | Heading autopilot of the frigate | 1 | a few s |
| [`SIMzeefakkel`](msspy/craft/ship_sim.py) | Heading autopilot of the Zeefakkel | 1 | a few s |
| [`SIMmariner`](msspy/craft/ship_sim.py) | Heading autopilot or path following of the Mariner ship | 2 | 20 s |
| [`SIMnavalvessel`](msspy/craft/ship_sim.py) | Heading control of the multipurpose naval vessel | 3 | a few s |
| [`SIMnorthernClipper`](msspy/craft/ship_sim.py) | Dynamic positioning of the Northern Clipper | 3 | a few s |
| [`SIMtanker`](msspy/craft/ship_sim.py) | Heading control of the tanker | 2 | a few s |
| [`SIMsemisub`](msspy/craft/ship_sim.py) | Dynamic positioning of the semisubmersible | 2 | a few s |
| [`SIMosv`](msspy/craft/ship_sim.py) | Dynamic positioning of the offshore supply vessel | 3 | 35 s |
| [`SIMhydroVessel`](msspy/craft/hydrovessel_sim.py) | A vessel in waves and current, under DP or heading control | 6 | 20 s |

**Underwater vehicles and the snake robot**

| Name | Simulation | Figures | Run time |
|---|---|---|---|
| [`SIMdsrv`](msspy/craft/auv_sim.py) | Depth control of the deep submergence rescue vehicle | 2 | a few s |
| [`SIMnpsauv`](msspy/craft/auv_sim.py) | The Naval Postgraduate School AUV | 7 | 45 s |
| [`SIMremus100`](msspy/craft/auv_sim.py) | The REMUS 100 AUV in waves and ocean currents | 10 | 55 s |
| [`SIMlauvMarie`](msspy/craft/auv_sim.py) | The LAUV Marie in waves and ocean currents | 7 | 45 s |
| [`SIMblueROV2`](msspy/craft/rov_sim.py) | Waypoint and depth control of the BlueROV2 | 5 | 10 s |
| [`SIMblueROV2Heavy`](msspy/craft/rov_sim.py) | Waypoint and depth control of the BlueROV2 Heavy | 5 | 15 s |
| [`SIMeelume`](msspy/craft/snake_sim.py) | Pose and joint control of the Eelume snake robot | 6 | 5 min |

**Surface and air vehicles**

| Name | Simulation | Figures | Run time |
|---|---|---|---|
| [`SIMotter`](msspy/craft/usv_sim.py) | The Otter USV carrying a payload | 6 | 45 s |
| [`SIMsurveyUSV`](msspy/craft/usv_sim.py) | Station keeping of the survey USV, without and with a gyro | 1 | 15 s |
| [`SIMskywalkerX8`](msspy/craft/uav_sim.py) | Path following of the Skywalker X8 in wind | 1 | 15 s |

**Navigation and attitude estimation**

| Name | Simulation | Figures | Run time |
|---|---|---|---|
| [`SIMquatMEKF`](msspy/ins/sim.py) | Attitude estimation with the multiplicative extended Kalman filter | 2 | 25 s |
| [`SIMquatObserver`](msspy/ins/sim.py) | Attitude estimation with the nonlinear quaternion observer | 2 | 25 s |
| [`SIMaidedINSheave`](msspy/ins/sim.py) | Heave estimation with an INS aided by pressure | 1 | 30 s |
| [`SIMaidedINSeuler`](msspy/ins/sim.py) | Aided INS with Euler angles | 2 | 45 s |
| [`SIMaidedINSquat`](msspy/ins/sim.py) | Aided INS with a unit quaternion | 2 | 30 s |

The BlueROV2 programs use the random numbers of MATLAB's `rng(1)`, so the waves
are those of MATLAB.

#### Run a simulation from CLI

```bash
python -m msspy SIMremus100
```

The figure windows open when the simulation is done; close them to end the
program. To save the figures as PNG files (300 dpi) as well, give a base name:

```bash
python -m msspy SIMremus100 --basename out/remus100
```

This writes `out/remus100_fig1.png`, `out/remus100_fig2.png`, and so on, with the
figure numbers of MATLAB.

| Option | Effect |
|---|---|
| `--basename NAME` | save figure `n` as `NAME_fig<n>.png` |
| `--no-display` | open no window, for instance on a server |
| `--animate` | replay the run too, for `SIMclarke83`, `SIMnavalvessel` and `SIMeelume` |
| `--T-final SECONDS` | change the simulated time |
| `--seed N` | seed the random numbers, where the program draws some |
| `--help` | describe the program and its options |

`SIMclarke83`, `SIMnavalvessel` and `SIMeelume` can also replay the run as an
animation: the ship moving along its path, or the robot in 3-D beside the robot
it should follow. It opens with the figures:

```bash
python -m msspy SIMclarke83 --animate
```

With `--basename`, it is saved as a GIF, here `out/clarke_anim.gif`:

```bash
python -m msspy SIMclarke83 --animate --basename out/clarke --no-display
```

Drawing a ship animation adds some seconds. `SIMeelume` takes a few minutes to
simulate its 500 s, so `--T-final 100` gives a quicker look.

The arguments of the function behind a program are options too:

```bash
python -m msspy SIMremus100 --ControlFlag 1 --Hs 0.5 --w0 2 --beta-wave 1.2
```

If no window opens, Matplotlib has found no window toolkit (on Debian and Ubuntu,
install `python3-tk`), or there is no graphical session: use `--basename` with
`--no-display`.

The settings that MATLAB asks for in menus (control law, waves, current, vessel,
and so on) are the arguments of the function: change them with an option. Where
a program starts with other values than the function's defaults, to show more
figures, they are in `SETTINGS` at the end of the module, as in
[`msspy.craft.usv_sim`](msspy/craft/usv_sim.py).

`SIMhydroVessel` also has the setup window of MATLAB, in
[`msspy.hydro.gui`](msspy/hydro/gui.py):

```bash
msspy guiSIMhydroVessel
```

Open a vessel file (`.mat`) or an MSS-Capytaine `config.json`, edit the sea
state, the initial state, the damping and the controller, then run the
simulation, plot the hydrodynamic data or check the file. The window needs
Tkinter, which comes with Python from python.org; on Debian and Ubuntu, install
`python3-tk`. Its settings start from generic defaults, not from the preset of
the vessel that `msspy SIMhydroVessel` uses: `supply.mat`, for instance, starts
with the heading autopilot and not with DP.

With a case of [MSS-Capytaine](https://github.com/cybergalactic/MSS-Capytaine)
open, "View geometry" draws its source hull above the panels that the solver
saved. The cases are not part of this package: take them from a clone of that
repository. The same figure is a function, which also draws a case that has not
been solved yet:

```python
from msspy.hydro.geometry import plotVesselGeometry

plotVesselGeometry("MSS-Capytaine/vessels/supply/config.json")
```

#### Run a simulation from Python API

Each MSS script `SIMname.m` is a function `SIMname` that returns a dictionary of
time histories, with angles in radians. The choices of the MATLAB menus are
keyword arguments, with the same defaults. The function `plotSIMname`, in the
same module, draws the figures from this dictionary:

```python
from msspy.craft.auv_sim import SIMremus100, plotSIMremus100

data = SIMremus100(T_final=60, ControlFlag=4, Hs=0.5, w0=2.0)
depth = data["x"][:, 8]
figures = plotSIMremus100(data, basename="out/remus100", display=False)
```

`basename` and `display` (default `True`) work like the options `--basename` and
`--no-display`. The result is a dictionary of Matplotlib figures, with the MATLAB
figure numbers as keys.

The curves are those of MATLAB. Vertical axes of Down values (depth, heave
position, Down velocity and the heave velocity `w`) point downwards, where
MATLAB does so only for some. Panels that show several components together
(North, East and Down, or `u`, `v` and `w`) keep the usual direction. Colors differ, legends are added where several
curves share a panel, and the photo and particulars windows of the vehicle and
the ship images are left out. `displayVehicleData` of
[`msspy.library.plotting`](msspy/library/plotting.py) draws such a window; the
photos are those of the MSS submodule.

The three animations have functions too, `animateSIMname`, with the arguments of
the plot functions. They return a Matplotlib animation, which you must keep in a
variable while it is shown. `msspy.library.animation.animateShip` moves a ship
along any path:

```python
from msspy.craft.ship_sim import SIMclarke83, animateSIMclarke83

data = SIMclarke83()
animation = animateSIMclarke83(data, basename="out/clarke", display=False)
```

MATLAB draws a picture of a Viking ship, which does not turn. Here the ship is
an outline that points along its yaw angle.

The plot functions share the figure handling, the colors and the drawing helpers
of [`msspy.library.plotting`](msspy/library/plotting.py). Matplotlib is only
imported when a figure is drawn.

The simulations are in these modules:

| Module | Functions |
|---|---|
| [`msspy.craft.auv_sim`](msspy/craft/auv_sim.py) | `SIMdsrv`, `SIMlauvMarie`, `SIMnpsauv`, `SIMremus100` |
| [`msspy.craft.rov_sim`](msspy/craft/rov_sim.py) | `SIMblueROV2`, `SIMblueROV2Heavy` |
| [`msspy.craft.ship_sim`](msspy/craft/ship_sim.py) | `SIMclarke83`, `SIMcontainer`, `SIMfrigate`, `SIMmariner`, `SIMnavalvessel`, `SIMnorthernClipper`, `SIMosv`, `SIMsemisub`, `SIMtanker`, `SIMzeefakkel` |
| [`msspy.craft.usv_sim`](msspy/craft/usv_sim.py) | `SIMotter`, `SIMsurveyUSV` |
| [`msspy.craft.uav_sim`](msspy/craft/uav_sim.py) | `SIMskywalkerX8` |
| [`msspy.craft.snake_sim`](msspy/craft/snake_sim.py) | `SIMeelume` |
| [`msspy.craft.hydrovessel_sim`](msspy/craft/hydrovessel_sim.py) | `SIMhydroVessel` |
| [`msspy.ins.sim`](msspy/ins/sim.py) | `SIMaidedINSeuler`, `SIMaidedINSheave`, `SIMaidedINSquat`, `SIMquatMEKF`, `SIMquatObserver` |

Where MATLAB uses a toolbox solver, the port uses SciPy: `SIMosv` allocates
thrust with SLSQP instead of `fmincon`, and `SIMskywalkerX8` trims with least
squares instead of `fminsearch`.

### Examples

The scripts of `mssExamples` are also available as functions of the same name:
`exName` replaces `exName.m`. Instead of plotting and printing, it returns the
data, with angles in radians. To draw the figures, pass this data to
`plotExName`, found in the same module:

```python
from msspy.examples.control import exSMC, plotExSMC

data = exSMC(flag=2)
heading = data["psi"]
plotExSMC(data, basename="out/smc")  # out/smc_fig1.png, and a window
```

The plot functions take the same `basename` and `display` arguments as those of
the simulations (see
[Run a simulation from Python API](#run-a-simulation-from-python-api)). Depth,
heave position and heave velocity axes point downwards. `exAUVHydrostatics`,
`exBoxShapedShip`, `exShipHydrostatics`, `exLQR`, `exLQtrack`, `exObsCtr`,
`exQuest` and `exRegularWaveEstimation` draw nothing.

Run an example by its name, with the arguments of its function as options.
Without figures, or with `--no-display` and no `--basename`, the fields of the
result are printed:

```bash
python -m msspy exSMC --flag 2 --basename out/smc
```

```bash
python -m msspy exAUVHydrostatics --phi 0.1 --theta 0.2
```

Some programs have no default for an argument, as here for the roll and pitch
angles: `--help` marks these options as required.

| Module | Functions |
|---|---|
| [`msspy.examples.estimation`](msspy/examples/estimation.py) | `exEKF`, `exEKFparameterEstimation`, `exINSwaveFilter`, `exKF`, `exKalmanWavefilterAutopilot`, `exOtterEKF`, `exPassiveObs`, `exPassiveWavefilterAutopilot`, `exPassiveWavefilterDP`, `exQuest`, `exWaveFreqObserver` |
| [`msspy.examples.control`](msspy/examples/control.py) | `exFeedback`, `exIntWindup`, `exKT`, `exLQFinHor`, `exLQR`, `exLQtrack`, `exObsCtr`, `exQuadProg`, `exRefMod`, `exSMC`, `exSTA` |
| [`msspy.examples.analysis`](msspy/examples/analysis.py) | `exFFT`, `exLinspec`, `exMDS`, `exMSI`, `exNomoto`, `exRegularWaveEstimation`, `exResonance` |
| [`msspy.examples.hydrostatics`](msspy/examples/hydrostatics.py) | `exAUVHydrostatics`, `exBoxShapedShip`, `exLoadCondition`, `exPlotGM`, `exShipHydrostatics` |
| [`msspy.examples.paths`](msspy/examples/paths.py) | `exHermiteWaypoints`, `exHybridPath`, `exPathGen`, `exSpline` |
| [`msspy.examples.maneuvering`](msspy/examples/maneuvering.py) | `exManeuveringModel`, `exPullout`, `exRRD1`, `exRRD2`, `exRRD3`, `exTurnCircle`, `exZigZag` |
| [`msspy.examples.vehicle_control`](msspy/examples/vehicle_control.py) | `exMovingMass`, `exUSVgyrostab`, `exWOPC` |
| [`msspy.examples.waves`](msspy/examples/waves.py) | `exPlotRAO`, `exWaveForceRAO`, `exWaveMotionRAO` |
| [`msspy.examples.forces`](msspy/examples/forces.py) | `exWageningen`, `exWindForce` |

Where MATLAB asks in a prompt, menu or dialog, the choice is a keyword or
argument. The long simulations (`exManeuveringModel`, `exUSVgyrostab`, `exWOPC`)
take some tens of seconds; a shorter `T_final` speeds them up.

`exINSwaveFilter` and `exWaveFreqObserver` discretize the wave filter with
Tustin's method. MATLAB writes `'tutsin'` there, which `c2d` should reject.

### Demos

| Demo | What it shows | Command |
|---|---|---|
| [`KinDemo`](msspy/demos.py) | Euler-angle and quaternion kinematics for the same angular velocity | `msspy KinDemo` |
| [`ManDemo`](msspy/demos.py) | a turning circle (1), zigzag (2) or pull-out (3) maneuver | `msspy ManDemo --demo 1` |
| [`StabDemo`](msspy/demos.py) | the stability of a ship after a yaw impulse, without (1) or with control (2 to 4) | `msspy StabDemo --maneuver 1` |
| [`WaveDemo`](msspy/demos.py) | the modified Pierson-Moskowitz, JONSWAP and Torsethaugen wave spectra | `msspy WaveDemo` |
| [`Demo_FDIRadMod_WA`](msspy/fdi/demos.py) | a radiation model identified with the infinite-frequency added mass known | `msspy Demo_FDIRadMod_WA` |
| [`Demo_FDIRadMod_NA`](msspy/fdi/demos.py) | the same without it, so that the added mass is estimated | `msspy Demo_FDIRadMod_NA` |

The first four are functions of [`msspy.demos`](msspy/demos.py), drawn by `plotKinDemo`,
`plotStabDemo` and `plotWaveDemo` of the same module; `ManDemo` runs
`exTurnCircle`, `exZigZag` or `exPullout`, whose plot functions draw its results.
The last two are in [`msspy.fdi.demos`](msspy/fdi/demos.py), and
[`msspy.fdi.plots`](msspy/fdi/plots.py) draws their figures. With `--no-display`
and no `--basename`, the identified model is printed.

## Differences from MATLAB

- MATLAB row and column vectors are 1-D NumPy arrays; multiple outputs are tuples.
- Indices (waypoints, path samples) start at 0.
- Functions that keep `persistent` variables are classes with the same name.
  Create the object once, then call it with the MATLAB arguments. Create a new
  object where MATLAB would use `clear`.
- Functions compute and return data; apart from the `display*` ones, they neither
  plot nor print. The figures of
  the `SIM*` scripts, the examples and the demos are separate functions (see
  [Simulations](#simulations) and [Examples](#examples)), and so are those of
  [`msspy.hydro.plots`](msspy/hydro/plots.py) and
  [`msspy.fdi.plots`](msspy/fdi/plots.py). The animations replay a simulation once it has run,
  where `SIMeelume` of MATLAB draws the robot while it simulates.
- `plotVesselGeometry` is the viewer of MSS-Capytaine, ported from that
  repository, not from MSS. It takes the path of a case, not its name, and reads
  any `config.json`, also outside the MSS-Capytaine folders.
- `gdf2body`, `gdf_edit` and `gdf_waterline` take as arguments what MATLAB
  prompts for or sets in the script, and draw nothing: `plotGdf2body`,
  `plotGdf_edit` and `plotGdf_waterline` do. `gdf_waterline` cannot run in MSS
  as published; here it clips the panels at the waterline.
- `retardation2ss` needs no toolbox: the two functions of the Robust Control
  Toolbox that it calls are written from the published methods. Its transfer
  function has been compared with those of an old release of the toolbox
  (1988-2004) run in GNU Octave, not with a current MATLAB.
- A vessel is a dictionary with the fields of the MATLAB structure.
  [`msspy.hydro.vessels.loadVessel`](msspy/hydro/vessels.py) reads a `.mat` file. The files of the
  `CRAFT` models and of the `hydroVesselConfig` presets are part of the package
  (copies from MSS, MIT license); pass a path to load another one.
- `computeManeuveringModel` returns a new dictionary and never prompts: where
  MATLAB would ask, it uses the upstream default, or raises if there is none.
- MATLAB structures passed to vehicle models (`vessel`, `gyro`, flight
  parameters) are dictionaries with the same field names.
- Functions that draw random numbers take an optional `rng`
  (`numpy.random.Generator`). The same seed does not reproduce MATLAB's numbers.
- `FDIRadMod` and `vessel2ss` never prompt. The frequency range, wild points and
  model order that MATLAB asks for are keyword arguments; by default all data
  and the automatic order are used. `vessel2ss` returns the model and saves no
  file. Fits of high order are ill-conditioned: check the response, not the
  coefficients.

## Development

### Install from source

```bash
git clone --recurse-submodules https://github.com/Gjacquenot/MSSpy.git
```

```bash
cd MSSpy && pip install -e ".[test,lint,plot]"
```

```bash
pytest
```

### Code quality

`pytest` prints a coverage report with the lines that no test runs. CI fails
below 90% coverage.

```bash
ruff check --fix
```

```bash
ruff format
```

Every function has type hints, and `ruff check` fails on one that lacks them. The
package is marked as typed (`py.typed`), so type checkers read the hints in your
own code too. The library itself is not yet clean under `mypy`.

### Layout

| Path | Content |
|---|---|
| [`msspy/`](msspy) | Python package: [`msspy.library`](msspy/library), [`msspy.gnc`](msspy/gnc), [`msspy.craft`](msspy/craft), [`msspy.ins`](msspy/ins), [`msspy.hydro`](msspy/hydro), [`msspy.fdi`](msspy/fdi), [`msspy.examples`](msspy/examples) and [`msspy.demos`](msspy/demos.py) |
| [`msspy/craft/*_sim.py`](msspy/craft) | The simulations, by kind of vehicle; those of navigation are in [`msspy/ins/sim.py`](msspy/ins/sim.py) |
| [`msspy/craft/__init__.py`](msspy/craft/__init__.py) | The command line of the simulations, examples and demos |
| [`msspy/__main__.py`](msspy/__main__.py) | The entry point of `python -m msspy` |
| [`upstream/MSS/`](https://github.com/cybergalactic/MSS) | Original MSS, a git submodule pinned to one commit |
| [`porting.toml`](porting.toml) | Which upstream files are ported, and at which version |
| [`tests/golden/`](tests/golden) | Reference outputs generated by running the originals in GNU Octave |
| [`tests/toolbox/`](tests/toolbox) | Reference outputs that need a MATLAB toolbox; [`generate.m`](tests/toolbox/generate.m) records them, and CI does not run it |
| [`tools/upstream_status.py`](tools/upstream_status.py) | Lists upstream changes that affect the port |

### Porting a function

1. Add test cases to `tests/golden/generate.m`, then run it from the repository root:

   ```bash
   octave-cli tests/golden/generate.m
   ```

2. Write the Python function under [`msspy/`](msspy), keeping the upstream name.
3. End its docstring with the header of the MATLAB file, under
   `MATLAB documentation`, writing `Original author:` for `Author:`.
4. Add a test comparing it with the generated data.
5. Add an entry to `porting.toml`.

### Following upstream

A weekly GitHub Actions job (`upstream`) compares `porting.toml` with upstream
`master` and fails when a ported file has changed. To update:

1. Move the submodule to the new commit:

   ```bash
   git submodule update --remote upstream/MSS
   ```

2. Run `octave-cli tests/golden/generate.m` and `pytest`.
3. Review each file that `tools/upstream_status.py` lists, update the Python
   code and its `blob` hash in `porting.toml`, then commit.

## Status of the port

**Status:** 284 of the 303 `.m` files of MSS are ported, at upstream commit
`bd7c314`. The 19 others are in the last column and below the table. Nothing is
published on PyPI.

| Upstream | Ported | Not yet ported |
|---|---|---|
| `LIBRARY` | kinematics, modeling, environment, numerical methods, signal filters, motion sickness, constants, `vesselPeriods`, maneuvering tests, `waveresponse345`, `animateShip` | |
| `GNC` | guidance, control, reference models, paths, navigation, allocation, `lqtracker`, `nomoto`, unit conversions, `displayVesselStructure` | `controlMethod` (a dialog), `isoctave`, `obsolete` |
| `HYDRO` | `wamit2vessel`, `computeManeuveringModel`, `checkHydroVessel`, `DPperiods`, `Hoerner`, `cylinderDrag`, transfer function and retardation tools, `hydroVesselConfig`, `vessel2ss`, the WAMIT `config_parameters`, the data plots, the GDF geometry scripts, `displayHydroData`, `retardation2ss`, the setup window `guiSIMhydroVessel` | `mss_interp2` (use SciPy) |
| `CRAFT` | `DSRV`, `remus100`, `npsauv`, merchant and naval ships, `rig`, `otter_legacy`, `surveyUSV`, `skywalkerX8`, `osv`, `otter`, `lauvMarie`, `blueROV2`, `blueROV2Heavy`, `hydroVessel`, `eelume` and its kinematics utilities, the `SIM*` simulation scripts and their figures, ship data scripts and naval vessel RAOs, the animations of `SIMclarke83`, `SIMnavalvessel` and `SIMeelume`, `displayVehicleData` | `shipsOrient` (plotting fragment) |
| `INS` | `functions`, the `SIM*` simulation scripts and their figures | |
| `FDI_TOOLBOX` | `FDIRadMod`, `EditAB`, `ident_retardation_FD`, `ident_retardation_FDna`, `fit_siso_fresp`, the two demos and their plots | |
| `mssExamples` | all examples and their figures | `exINS_*`, which only refer to the `SIMaidedINS*` scripts, and `displayMfileHeader` |
| `mssDemos` | `KinDemo`, `ManDemo`, `StabDemo`, `WaveDemo` and their figures | |

The two `Contents.m`, `mssCraft`, `mssHelp` and `mssPath`, which list files and
set up the MATLAB path, are not ported either.

## License

MIT, see [LICENSE](LICENSE). Please cite MSS when using this port:

> Fossen, Thor I. (2026). *Marine Systems Simulator (MSS)* [Computer software]. https://github.com/cybergalactic/MSS
