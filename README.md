# MSSpy: Marine Systems Simulator in Python

[![Documentation](https://readthedocs.org/projects/msspy/badge/?version=latest)](https://msspy.readthedocs.io)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FGjacquenot%2FMSSpy%2Fbadges%2Fcoverage.json)](https://github.com/Gjacquenot/MSSpy/actions/workflows/coverage.yml)

`msspy` is a Python library to **create and simulate the dynamic behavior of
marine systems**: ships, offshore vessels, underwater vehicles, surface craft,
an unmanned aircraft and a snake robot, with their guidance, navigation and
control. It comes with ready-made simulations, examples and demos.

![A REMUS 100 AUV follows four waypoints in an ocean current](https://msspy.readthedocs.io/en/latest/_images/mission.gif)

The REMUS 100 AUV follows four waypoints in an ocean current. This is the mission
of [Write a mission for an underwater vehicle](#write-a-mission-for-an-underwater-vehicle)
in calm water, replayed.

It is an **unofficial** port of the
[Marine Systems Simulator (MSS)](https://github.com/cybergalactic/MSS), a
MATLAB/Octave library by Thor I. Fossen. This project is not affiliated with or
endorsed by the MSS author. MATLAB and Octave are not needed to use it.

The documentation, with the API of each module, is at
<https://msspy.readthedocs.io>.

`msspy` is both the distribution and the import name. This port is not on PyPI,
and the `msspy` package found there does not contain it: install it from GitHub,
as below.

## Quick start

With Python 3.11 or later, in a [virtual environment](#install):

```bash
pip install "msspy[plot] @ https://github.com/Gjacquenot/MSSpy/archive/main.tar.gz"
```

Then run the heading autopilot of a frigate, and draw its figure:

```python
from msspy.craft.ship_sim import SIMfrigate, plotSIMfrigate

data = SIMfrigate()  # the simulation of SIMfrigate.m of MSS
plotSIMfrigate(data)
```

![Yaw rate, yaw angle and rudder angle of the frigate](https://msspy.readthedocs.io/en/latest/_images/quickstart.png)

`msspy SIMfrigate` does the same from the command line. To change the code of
`msspy`, [install it from source](#install) instead.

## Table of Contents

- [Quick start](#quick-start)
- [What the repository contains](#what-the-repository-contains)
  - [Related software](#related-software)
- [Getting started](#getting-started)
  - [Try it online](#try-it-online)
  - [Install](#install)
  - [Get help: the entry points](#get-help-the-entry-points)
  - [Run a first demo](#run-a-first-demo)
- [MSSpy library](#msspy-library)
  - [The library](#the-library)
  - [Simulations](#simulations)
    - [Choose a simulation](#choose-a-simulation)
    - [Run a simulation from CLI](#run-a-simulation-from-cli)
    - [Run a simulation from Python API](#run-a-simulation-from-python-api)
    - [Setup window of a hydrodynamic vessel](#setup-window-of-a-hydrodynamic-vessel)
  - [Examples](#examples)
  - [Demos](#demos)
  - [Create your own scenario](#create-your-own-scenario)
    - [Write a mission for an underwater vehicle](#write-a-mission-for-an-underwater-vehicle)
    - [Write a mission for a surface vehicle](#write-a-mission-for-a-surface-vehicle)
    - [Start from your own hull](#start-from-your-own-hull)
- [Conventions](#conventions)
  - [Frames and vehicle pose](#frames-and-vehicle-pose)
  - [Sea state and wave direction](#sea-state-and-wave-direction)
  - [Wave response](#wave-response)
- [Differences from MATLAB](#differences-from-matlab)
- [Development](#development)
  - [Set up for development](#set-up-for-development)
  - [Code quality](#code-quality)
  - [Build the documentation](#build-the-documentation)
  - [Layout](#layout)
  - [Porting a function](#porting-a-function)
  - [Following upstream](#following-upstream)
  - [Release a version](#release-a-version)
- [Status of the port](#status-of-the-port)
- [How to cite](#how-to-cite)
- [License](#license)

## What the repository contains

| Part | Content | Entry point |
|---|---|---|
| [Library](#the-library) | models of ships, a semisubmersible, AUVs, ROVs, USVs, a UAV and a snake robot; kinematics, modeling and numerical integration; waves, wind and ocean currents; guidance and control; inertial navigation and attitude estimation; hydrodynamic data of vessels and identification of their radiation models | `import msspy` |
| [Simulations](#simulations) | 26 closed-loop simulations, with their figures | `msspy SIMname` |
| [Examples](#examples) | 53 short programs, each on one method, and the 3 `exINS_*` of MSS that name their replacement | `msspy exName` |
| [Demos](#demos) | 6 demonstrations: kinematics, maneuvers, stability, waves and radiation models | `msspy KinDemo`, ... |

The [MSSpy Quick Reference](MSSpy%20Quick%20Reference.md) lists the functions by
topic, with their imports, as the
[MSS Quick Reference](https://github.com/cybergalactic/MSS/blob/master/MSS%20Quick%20Reference.md) does for MATLAB.
The theory behind the models and algorithms is in Fossen's
[Handbook of Marine Craft Hydrodynamics and Motion Control](https://wiley.fossen.biz/)
and the [MSS references](https://github.com/cybergalactic/MSS/blob/master/DOCS/REFERENCES.md).

### Related software

| Repository | Purpose |
|---|---|
| [**MSS**](https://github.com/cybergalactic/MSS) | Marine Systems Simulator for MATLAB and GNU Octave, which MSSpy ports |
| [**MSSpy**](https://github.com/Gjacquenot/MSSpy) | Python port of MSS by G. Jacquenot (2027), this repository |
| [**MSS-Capytaine**](https://github.com/cybergalactic/MSS-Capytaine) | Open-source Python add-on for computing hydrodynamic data for MSS; MSSpy loads the vessel files it writes |

## Getting started

### Try it online

Nothing to install: the notebook
[`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) runs a simulation,
lets you change a mission with sliders and animates it.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Gjacquenot/MSSpy/main?labpath=notebooks%2Fquickstart.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Gjacquenot/MSSpy?quickstart=1)

- [Binder](https://mybinder.org) is free and needs no account. Building the
  environment can take several minutes, and nothing is kept when the session
  ends.
- GitHub Codespaces gives you the whole repository in VS Code in the browser. It
  needs a GitHub account and counts against its Codespaces hours.

The setup window `guiSIMhydroVessel` needs a desktop, so it does not open there.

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

To remove the virtual environment, run this from the `MSSpy` folder:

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
| `msspy` | list the simulations, examples, demos and the setup window, each with a short description |
| `msspy NAME` | run one of them |
| `msspy NAME --help` | describe it, and each option with its meaning, unit and default |
| `msspy guiSIMhydroVessel` | open the [setup window](#setup-window-of-a-hydrodynamic-vessel) of `SIMhydroVessel` |
| `python -m msspy.craft.auv_sim SIMname` | run a simulation from the module that defines it |

Start with the list, then ask for the help of one program:

```bash
msspy
```

```bash
msspy SIMremus100 --help
```

The names tell what they are: `SIMname` is one of the [simulations](#simulations),
`exName` one of the [examples](#examples), `guiSIMhydroVessel` the
[setup window](#setup-window-of-a-hydrodynamic-vessel), and the rest are the
[demos](#demos). The frames, units and signs of the arguments are in
[Conventions](#conventions).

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
| [`msspy.craft`](msspy/craft) | models of the vehicles ([`msspy.craft.auv`](msspy/craft/auv.py), [`msspy.craft.ship`](msspy/craft/ship.py), ...), their simulations with their figures ([`msspy.craft.auv_sim`](msspy/craft/auv_sim.py), [`msspy.craft.ship_sim`](msspy/craft/ship_sim.py), ...), data of ships ([`msspy.craft.ship_data`](msspy/craft/ship_data.py)) and the command line |
| [`msspy.library`](msspy/library) | kinematics, rigid-body and added-mass modeling, numerical integration, filters, waves, wind and ocean currents, maneuvering, and the helpers of the figures ([`msspy.library.plotting`](msspy/library/plotting.py)) |
| [`msspy.gnc`](msspy/gnc) | guidance, control, reference models, paths, control allocation, Nomoto models ([`msspy.gnc.nomoto`](msspy/gnc/nomoto.py)) |
| [`msspy.ins`](msspy/ins) | inertial navigation and attitude estimation |
| [`msspy.hydro`](msspy/hydro) | hydrodynamic data of vessels and their plots ([`msspy.hydro.plots`](msspy/hydro/plots.py)), WAMIT configurations ([`msspy.hydro.wamit_config`](msspy/hydro/wamit_config.py)) and geometry files ([`msspy.hydro.gdf`](msspy/hydro/gdf.py)), hulls of [MSS-Capytaine](https://github.com/cybergalactic/MSS-Capytaine) cases ([`msspy.hydro.geometry`](msspy/hydro/geometry.py)), state-space models |
| [`msspy.fdi`](msspy/fdi) | identification of radiation models from frequency-domain data |

[Create your own scenario](#create-your-own-scenario) shows how to put these
pieces together.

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
| [`SIMotter`](msspy/craft/usv_sim.py) | Heading control or path following of the Otter USV with a payload | 6 | 45 s |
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

#### Run a simulation from CLI

```bash
msspy SIMremus100
```

The figure windows open when the simulation is done; close them to end the
program. To save the figures as PNG files (300 dpi) as well, give a base name:

```bash
msspy SIMremus100 --basename out/remus100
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
msspy SIMclarke83 --animate
```

With `--basename`, it is saved as a GIF, here `out/clarke_anim.gif`:

```bash
msspy SIMclarke83 --animate --basename out/clarke --no-display
```

Drawing a ship animation adds some seconds. `SIMeelume` takes a few minutes to
simulate its 500 s, so `--T-final 100` gives a quicker look.

The arguments of the function behind a program are options too:

```bash
msspy SIMremus100 --ControlFlag 1 --Hs 0.5 --w0 2 --beta-wave 1.2
```

If no window opens, Matplotlib has found no window toolkit (on Debian and Ubuntu,
install `python3-tk`), or there is no graphical session: use `--basename` with
`--no-display`.

The settings that MATLAB asks for in menus (control law, waves, current, vessel,
and so on) are the arguments of the function: change them with an option. Where
a program starts with other values than the function's defaults, to show more
figures, they are in `SETTINGS` at the end of the module, as in
[`msspy.craft.usv_sim`](msspy/craft/usv_sim.py).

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
figure numbers as keys. Matplotlib is only imported when a figure is drawn.

The three animations are functions too, `animateSIMname`, with the arguments of
the plot functions. Keep the Matplotlib animation that they return in a variable
while it is shown.
[`msspy.library.animation`](msspy/library/animation.py) also has `animateShip`,
which moves a ship along any path.

#### Setup window of a hydrodynamic vessel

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
[Run a simulation from Python API](#run-a-simulation-from-python-api)).
`exAUVHydrostatics`,
`exBoxShapedShip`, `exShipHydrostatics`, `exLQR`, `exLQtrack`, `exObsCtr`,
`exQuest` and `exRegularWaveEstimation` draw nothing. As in MSS, `exINS_AHRS`,
`exINS_Euler` and `exINS_MEKF` only name the `SIMaidedINS*` simulation that
replaced them.

Run an example by its name, with the arguments of its function as options.
Without figures, or with `--no-display` and no `--basename`, the fields of the
result are printed:

```bash
msspy exSMC --flag 2 --basename out/smc
```

```bash
msspy exAUVHydrostatics --phi 0.1 --theta 0.2
```

Some programs have no default for an argument, as here for the roll and pitch
angles: `--help` marks these options as required.

| Module | Functions |
|---|---|
| [`msspy.examples.estimation`](msspy/examples/estimation.py) | `exEKF`, `exEKFparameterEstimation`, `exINS_AHRS`, `exINS_Euler`, `exINS_MEKF`, `exINSwaveFilter`, `exKF`, `exKalmanWavefilterAutopilot`, `exOtterEKF`, `exPassiveObs`, `exPassiveWavefilterAutopilot`, `exPassiveWavefilterDP`, `exQuest`, `exWaveFreqObserver` |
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

### Create your own scenario

To change only the settings of a ready-made simulation, use its
[options](#run-a-simulation-from-cli) or the
[arguments of its function](#run-a-simulation-from-python-api). Beyond that,
write your own mission for a vehicle of the library, or start from your own
hull.

A mission is a loop. At each time step, guidance gives a reference, the
controller turns it into actuator commands, and the vehicle model, which returns
the time derivative of its state, is integrated. Guidance laws and controllers
that have a memory, such as `ALOSpsi`, are objects: create them once for each
run, before the loop. The two missions below run in calm water and in waves, and
plot both. Waves act on a hull through its force RAOs (response amplitude
operators): `waveForceRAO` gives the first-order loads, which oscillate, and
`waveDriftRAO` the mean drift loads. Keep the `waves` that `waveForceRAO`
returns, as it holds the phase of each wave component. The seeded `rng` gives the
same sea on each run, and [Conventions](#conventions) gives the directions and
signs.

#### Write a mission for an underwater vehicle

Here the REMUS 100 AUV follows four waypoints at 3 m depth in an ocean current,
with gains chosen for this example, in calm water and in a sea of 1 m
significant wave height. Save it as `underwater.py` and run
`python underwater.py`:

```python
import matplotlib.pyplot as plt
import numpy as np

from msspy.craft.auv import remus100
from msspy.gnc.guidance import ALOSpsi, Waypoints
from msspy.hydro.vessels import loadVessel
from msspy.library.kinematics import Hmtrx, ssa
from msspy.library.numerical_methods import rk4
from msspy.library.wave_response import (
    waveDriftRAO,
    waveForceRAO,
    waveInitialization,
)

# 1. The mission and the current
waypoints = Waypoints(x=[0, 100, 100, 0], y=[0, 0, 100, 100])  # north, east (m)
z_d = 3.0  # depth to hold (m)
Vc, betaVc = 0.3, np.deg2rad(90)  # current: speed (m/s), heading it flows to (rad)
h, T_final = 0.05, 160.0  # time step and duration (s)

# 2. The sea state, and the wave data of this hull
sea = {"Hs": 1.0, "w0": 1.5, "spectrumType": "JONSWAP"}  # height (m), peak (rad/s)
sea |= {"numFreqIntervals": 100, "spreadingFlag": True, "numDirections": 24}
beta_wave = np.deg2rad(140)  # the waves travel towards this direction, from North
vessel = loadVessel("remus100.mat")  # wave force RAOs, given at the CG
_, sea_waves = waveInitialization(vessel, sea, rng=np.random.default_rng(1))
H = Hmtrx(vessel["r_bG"])  # lever arm from CO to CG


def model(x, ui, tau_wave):
    """The vehicle model, with the wave loads at CO added."""
    xdot, _, M = remus100(x, ui, Vc, betaVc)
    xdot[:6] += np.linalg.solve(M, tau_wave)
    return xdot


def run(waves=None):
    """The loop: guidance, control, then the vehicle. No waves: calm water."""
    x = np.zeros(12)  # u v w p q r, north east down, roll pitch yaw
    x[0], x[8] = 1.0, z_d
    guidance = ALOSpsi()  # it has a memory: a new object for each run
    log = []
    for k in range(int(T_final / h)):
        u, v, q, r = x[[0, 1, 4, 5]]
        north, east, depth, theta, psi = x[[6, 7, 8, 10, 11]]
        psi_ref, _, _, _ = guidance(north, east, 15, 0.002, h, 10, waypoints)
        delta_r = -1.0 * ssa(psi - psi_ref) - 2.0 * r  # rudder for the heading
        theta_d = 0.1 * (depth - z_d)  # pitch that brings the depth back
        delta_s = 1.5 * ssa(theta - theta_d) + 2.0 * q  # stern plane for the pitch
        delta_r, delta_s = np.clip([delta_r, delta_s], -np.deg2rad(20), np.deg2rad(20))
        ui = [delta_r, delta_s, 1200]  # rudder, stern plane (rad), propeller (rpm)

        tau_wave = np.zeros(6)
        if waves is not None:
            U = np.hypot(u, v)  # the speed sets the encounter frequency
            tau1, _, waves = waveForceRAO(k * h, waves, U, psi, beta_wave, depth)
            tau2, waves = waveDriftRAO(waves, psi, beta_wave, depth)
            tau_wave = H.T @ (tau1 + tau2)  # from CG to CO

        log.append([k * h, north, east, psi, depth, np.rad2deg(theta)])
        x = rk4(model, h, x, ui, tau_wave)
    return np.array(log).T


# 3. The results, in calm water and in waves
calm, rough = run(), run(sea_waves)
t, north, east, psi, depth, pitch = calm

figure, (track, down, angle) = plt.subplots(3, figsize=(7, 10), layout="constrained")
for (time, n, e, _, d, a), label in ((rough, "waves"), (calm, "calm water")):
    track.plot(e, n, label=label)
    down.plot(time, d)
    angle.plot(time, a)
track.plot(waypoints.y, waypoints.x, "ko--")
track.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
track.legend()
down.set(ylabel="Depth (m)")
down.invert_yaxis()
angle.set(xlabel="Time (s)", ylabel="Pitch (deg)")
down.grid(True)
angle.grid(True)
plt.show()
```

In these waves the depth stays within 0.3 m of its set value and the pitch
swings between about −2° and 1°. Waves
fade with depth, which is why `waveForceRAO` takes it: raise `z_d` to see their
effect shrink.

To change the scenario, edit the waypoints, the current, the sea state or the
gains. Another vehicle has other inputs `ui`, which `help` describes, and its
`*_sim.py` module shows how MSS controls it.
[`SIMremus100`](msspy/craft/auv_sim.py) simulates a longer 3-D mission of this
vehicle, with waves too.

#### Write a mission for a surface vehicle

Here the Otter USV, 2 m long, follows the same waypoints. Its two propellers give
a surge force and a yaw moment. The sea has a significant wave height of 0.25 m,
large for such a craft. Save it as `surface.py` and run `python surface.py`:

```python
import matplotlib.pyplot as plt
import numpy as np

from msspy.craft.usv import otter
from msspy.gnc.guidance import ALOSpsi, Waypoints
from msspy.hydro.vessels import loadVessel
from msspy.library.kinematics import Hmtrx, ssa
from msspy.library.numerical_methods import rk4
from msspy.library.wave_response import (
    waveDriftRAO,
    waveForceRAO,
    waveInitialization,
)

# 1. The mission and the current
waypoints = Waypoints(x=[0, 100, 100, 0], y=[0, 0, 100, 100])  # north, east (m)
Vc, betaVc = 0.3, np.deg2rad(90)  # current: speed (m/s), heading it flows to (rad)
h, T_final = 0.05, 150.0  # time step and duration (s)

# 2. The sea state, and the wave data of this hull
sea = {"Hs": 0.25, "w0": 3.0, "spectrumType": "JONSWAP"}  # a 2 m craft: small waves
sea |= {"numFreqIntervals": 100, "spreadingFlag": True, "numDirections": 24}
beta_wave = np.deg2rad(140)  # the waves travel towards this direction, from North
vessel = loadVessel("otter_80kg.mat")  # wave force RAOs, given at the CG
_, sea_waves = waveInitialization(vessel, sea, rng=np.random.default_rng(1))
H = Hmtrx(vessel["main"]["CG"])  # lever arm from CO to CG

# 3. The vehicle: two propellers at the stern
vehicle = otter()
_, _, _, B_prop, n_min, n_max = vehicle()  # thrust matrix, shaft speed limits


def model(x, n, tau_wave):
    """The vehicle model, with the wave loads at CO added."""
    xdot, _, M, *_ = vehicle(x, n, V_c=Vc, beta_c=betaVc)
    xdot[:6] += np.linalg.solve(M, tau_wave)
    return xdot


def run(waves=None):
    """The loop: guidance, control, then the vehicle. No waves: calm water."""
    x = np.zeros(12)  # u v w p q r, north east down, roll pitch yaw
    n = np.zeros(2)  # shaft speeds of the left and right propellers (rad/s)
    guidance = ALOSpsi()  # it has a memory: a new object for each run
    log = []
    for k in range(int(T_final / h)):
        u, v, r, north, east, roll, theta, psi = x[[0, 1, 5, 6, 7, 9, 10, 11]]
        psi_ref, _, _, _ = guidance(north, east, 10, 0.002, h, 5, waypoints)
        tau_X = 100.0  # constant surge force (N)
        tau_N = -40.0 * ssa(psi - psi_ref) - 80.0 * r  # yaw moment (Nm)
        squared = np.linalg.solve(B_prop, [tau_X, tau_N])  # n |n| of each one
        n_c = np.clip(np.sign(squared) * np.sqrt(np.abs(squared)), n_min, n_max)

        tau_wave = np.zeros(6)
        if waves is not None:
            U = np.hypot(u, v)  # the speed sets the encounter frequency
            tau1, _, waves = waveForceRAO(k * h, waves, U, psi, beta_wave)
            tau2, waves = waveDriftRAO(waves, psi, beta_wave)
            tau_wave = H.T @ (tau1 + tau2)  # from CG to CO

        log.append([k * h, north, east, psi, np.rad2deg(roll), np.rad2deg(theta)])
        x = rk4(model, h, x, n, tau_wave)
        n += h / 0.1 * (n_c - n)  # the propellers answer in 0.1 s
    return np.array(log).T


# 4. The results, in calm water and in waves
calm, rough = run(), run(sea_waves)

figure, (track, roll, pitch) = plt.subplots(3, figsize=(7, 10), layout="constrained")
for (t, north, east, _, phi, theta), label in ((rough, "waves"), (calm, "calm water")):
    track.plot(east, north, label=label)
    roll.plot(t, phi)
    pitch.plot(t, theta)
track.plot(waypoints.y, waypoints.x, "ko--")
track.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
track.legend()
roll.set(ylabel="Roll (deg)")
pitch.set(xlabel="Time (s)", ylabel="Pitch (deg)")
roll.grid(True)
pitch.grid(True)
plt.show()
```

In these waves, roll and pitch reach 5° to 7° while the path hardly changes. A
surface vehicle gives no `depth` to the wave functions.
[`SIMotter`](msspy/craft/usv_sim.py) moves the payload of this vehicle off
centre, offers other guidance laws, and takes the waves as an option. For the hydrodynamic vessels,
[`SIMhydroVessel`](msspy/craft/hydrovessel_sim.py) applies the wave loads itself:
set `Hs`, `w0` and `beta_wave` in `cfg["environment"]`, where the script below
sets the current.

#### Start from your own hull

This is the route of the MSS guide
[How to Build Your Own Marine Craft Simulator](https://github.com/cybergalactic/MSS/blob/master/DOCS/BUILD-YOUR-OWN-SIMULATOR.md):

1. Compute the hydrodynamic data of your hull with
   [MSS-Capytaine](https://github.com/cybergalactic/MSS-Capytaine), installed
   separately, which writes `myVessel.mat`. To try the next steps without a hull
   of your own, copy its `vessels/testShip/testShip.mat` to that name. For WAMIT
   results, `wamit2vessel` of [`msspy.hydro.wamit`](msspy/hydro/wamit.py)
   returns the same structure: save it with
   `scipy.io.savemat("myVessel.mat", {"vessel": vessel})`.
2. Check the data in the [setup window](#setup-window-of-a-hydrodynamic-vessel):
   open the file, plot the hydrodynamic data and run a first simulation.
3. Simulate it from Python. `msspy SIMhydroVessel` takes only the vessels of
   the package; for your file, ask for the generic settings and edit them:

```python
from msspy.craft.hydrovessel_sim import SIMhydroVessel, plotSIMhydroVessel
from msspy.hydro.config import hydroVesselConfig

cfg = hydroVesselConfig("myVessel.mat", True)  # True: generic settings, for your file
cfg["environment"]["Vc"] = 0.3  # speed of the ocean current (m/s)
cfg["control"]["mode"] = "DPsystem"  # or "headingAutopilot"
cfg["simulation"]["T_final"] = 100  # duration (s)

data = SIMhydroVessel(cfg)
plotSIMhydroVessel(data, basename="out/myVessel")
```

   The damping inputs in `cfg["damping"]` must suit your hull: if a time
   constant is too long for it, the error says which value to stay under.

4. Add the propulsion and the control of your craft. `hydroVessel` returns the
   time derivative of the state under the forces that you give it. This
   continues the script above:

```python
import numpy as np

from msspy.craft.hydrovessel import hydroVessel
from msspy.library.numerical_methods import rk4

vessel = data["vessel"]  # the model that SIMhydroVessel built from your file
h = 0.02
x = np.zeros(12)  # u v w p q r, north east down, roll pitch yaw
for _ in range(int(60 / h)):
    tau = np.array([20e3, 0, 0, 0, 0, 50e3])  # from your actuators (N, Nm)
    x = rk4(hydroVessel, h, x, tau, vessel, 0.3, np.deg2rad(30))  # current
```

The [`otter`](msspy/craft/usv.py) and [`lauvMarie`](msspy/craft/auv.py) models
show how to extend this generic model for a craft. Validate your model against
measurements before you rely on it.

## Conventions

They are those of MSS and of Fossen's Handbook. Units are SI, and angles are in
radians unless a name says otherwise.

### Frames and vehicle pose

- **NED**, the inertial frame: x to the North, y to the East, z down.
- **BODY**, fixed to the craft: x forward, y to starboard, z down. Its origin
  **CO** is the point about which the equations of motion are written. It is not
  always the centre of gravity **CG**: `r_bG` is the vector from CO to CG.

| Vector | Components | Meaning | Frame |
|---|---|---|---|
| `eta` | `x, y, z, phi, theta, psi` | North, East and Down position (m); roll, pitch and yaw angles | NED |
| `nu` | `u, v, w, p, q, r` | surge, sway and heave velocity (m/s); roll, pitch and yaw rate (rad/s), of CO | BODY |
| `tau` | `X, Y, Z, K, M, N` | forces (N) and moments (Nm) at CO | BODY |

- **Signs:** positive roll puts the starboard side down, positive pitch the bow
  up, and positive yaw turns the bow from North towards East. Depth `z` and heave
  velocity `w` are positive downwards.
- **Rotation:** the Euler angles are applied in the order yaw, pitch, roll.
  `Rzyx(phi, theta, psi)` of
  [`msspy.library.kinematics`](msspy/library/kinematics.py) turns BODY vectors
  into NED, so the position rate is `Rzyx(...) @ nu[:3]` and the angle rates are
  `Tzyx(phi, theta) @ nu[3:]`, which is singular at a pitch of ±90°.
- **Quaternions** avoid that singularity. They are `[eta, eps1, eps2, eps3]`,
  the scalar part first. `remus100` also takes a state with them in place of the
  Euler angles, which has 13 entries.
- `ssa(angle)` maps an angle, such as a heading error, to [−π, π).
- **Order of the state vector:** it depends on the model. `remus100`, `otter` and
  `hydroVessel` use `x = [nu, eta]`, `northernClipper` uses `[x, y, psi, u, v, r]`,
  `mariner` uses `[u, v, r, x, y, psi, delta]` and `DSRV` uses
  `[w, q, x, z, theta]`. Read `help()` of the model.
- **Ocean current:** `Vc` is its speed (m/s) and `betaVc` the direction it flows
  **towards**, from North towards East. A vertical current is positive downwards.

### Sea state and wave direction

- **Sea state:** `Hs` is the significant wave height (m), four times the square
  root of the area under the spectrum, and `w0` its peak frequency (rad/s). The
  spectrum S(ω) is in m²s.
- **Direction:** `beta_wave` is the direction the waves travel **towards**, from
  North towards East. Weather reports give the direction waves come from, which
  differs by 180°.
- **Relative direction** β = `beta_wave − psi`:

| β | The waves travel | Sea |
|---|---|---|
| 0° | the way the craft heads | following |
| 90° | to starboard | beam, from port |
| 180° | against the craft | head |
| 270° | to port | beam, from starboard |

- **Spreading:** with `spreadingFlag`, the energy is spread over directions μ
  within ±90° of `beta_wave`, with the weight (2/π) cos² μ.
- **Wave components:** the sea is a sum of regular waves, each of amplitude
  `a = sqrt(2 S(ω) M(μ) Δω Δμ)`, where M is the spreading weight, and of random
  phase. The wave elevation is positive **upwards**, unlike z.
- **Encounter frequency:** ω_e = ω − ω² U cos(β) / g, in deep water, for a craft
  at forward speed U. It keeps its sign: it is negative when the craft overtakes
  the waves.

### Wave response

- **Tables:** `vessel["forceRAO"]` holds wave loads and `vessel["motionRAO"]`
  motions, both per metre of wave amplitude: N/m and Nm/m, or m/m and rad/m.
  Each has the frequencies `w` (rad/s) and, per degree of freedom, `amp` and
  `phase` (rad), one row per frequency and one column per direction of
  `vessel["headings"]`, which is β from 0° to 350° in steps of 10°.
- **Phase:** for a wave elevation `a cos(φ)`, the response is
  `a · amp · cos(φ + phase)`; a positive phase leads the wave. The components are
  those of `tau` and `eta`, with their signs. So in very long waves, which a
  craft follows like a water particle, heave has an amplitude of 1 m/m and a
  phase of 180° (up is negative z), and surge in a following sea a phase of −90°.
- **Reference point:** the tables refer to the point that
  `vessel["hydrodynamic_reference"]` names: CG for `s175`, `supply` and
  `remus100`, and the waterline origin of WAMIT for `tanker`, `fpso` and
  `semisub`. With `r` the vector from CO to that point, the loads at CO are
  `Hmtrx(r).T @ tau`.
- **Functions** of [`msspy.library.wave_response`](msspy/library/wave_response.py),
  after `waveInitialization`:
  `waveForceRAO` returns the first-order loads; `waveDriftRAO` the mean drift
  loads in surge, sway and yaw, from coefficients per squared wave amplitude;
  and `waveMotionRAO`, for a model initialized with `"motion"`, the wave-frequency
  `eta`, `nu` and acceleration, to add to those of the manoeuvring model.
- **Depth:** for a submerged craft, give `depth` (m, positive down). Below the
  depth at which the tables were computed, the first-order loads fade as
  exp(−k Δd) and the drift loads as exp(−2k Δd), with k = ω²/g.

## Differences from MATLAB

- MATLAB row and column vectors are 1-D NumPy arrays; multiple outputs are tuples.
- Indices (waypoints, path samples) start at 0.
- MATLAB opens a setup window for `SIMlauvMarie`, `SIMnpsauv`, `SIMremus100`,
  `SIMotter`, `SIMaidedINSeuler` and `SIMaidedINSquat`; here their choices are
  options and arguments.
- Functions that keep `persistent` variables are classes with the same name.
  Create the object once, then call it with the MATLAB arguments. Create a new
  object where MATLAB would use `clear`.
- Functions compute and return data; apart from the `display*` ones, they neither
  plot nor print. The figures of
  the `SIM*` scripts, the examples and the demos are separate functions (see
  [Simulations](#simulations) and [Examples](#examples)), and so are those of
  [`msspy.hydro.plots`](msspy/hydro/plots.py) and
  [`msspy.fdi.plots`](msspy/fdi/plots.py).
- The figures have the curves of MATLAB. Vertical axes of Down values (depth,
  heave position, Down velocity and the heave velocity `w`) point downwards,
  where MATLAB does so only for some. Panels that show several components
  together (North, East and Down, or `u`, `v` and `w`) keep the usual direction.
- In the figures, colors differ, legends are added where several curves share a
  panel, and the photo and particulars windows of the vehicle and the ship images
  are left out. `displayVehicleData` of
  [`msspy.library.plotting`](msspy/library/plotting.py) draws such a window; the
  photos are those of the MSS submodule.
- The animations replay a simulation once it has run, where `SIMeelume` of MATLAB
  draws the robot while it simulates. A ship is an outline that points along its
  yaw angle, not the Viking ship of MATLAB, which does not turn.
- `plotVesselGeometry` is the viewer of MSS-Capytaine, ported from that
  repository, not from MSS. It takes the path of a case, not its name, and reads
  any `config.json`, also outside the MSS-Capytaine folders.
- `gdf2body`, `gdf_edit` and `gdf_waterline` take as arguments what MATLAB
  prompts for or sets in the script, and draw nothing: `plotGdf2body`,
  `plotGdf_edit` and `plotGdf_waterline` do. `gdf_waterline` needs a file name:
  the tanker, which MATLAB takes by default, is not part of the package.
- `SIMosv` allocates thrust with SciPy's SLSQP instead of `fmincon`, and
  `SIMskywalkerX8` trims with least squares instead of `fminsearch`.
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
  The BlueROV2 programs are the exception: `msspy SIMblueROV2` and
  `msspy SIMblueROV2Heavy` draw the waves of MATLAB's `rng(1)`. Called from
  Python, the two functions need `rng=MatlabRng(1)`, from
  [`msspy.craft`](msspy/craft/__init__.py), for the same waves.
- `FDIRadMod` and `vessel2ss` never prompt. The frequency range, wild points and
  model order that MATLAB asks for are keyword arguments; by default all data
  and the automatic order are used. `vessel2ss` returns the model and saves no
  file. Fits of high order are ill-conditioned: check the response, not the
  coefficients. With method 3, such a fit can also end elsewhere than in Octave.

## Development

### Set up for development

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
below 90% coverage. The badge at the top of this page shows the coverage of
`main`, which the [`coverage`](.github/workflows/coverage.yml) workflow writes to
the `badges` branch.

```bash
ruff check --fix
```

```bash
ruff format
```

Every function has type hints, and `ruff check` fails on one that lacks them. The
package is marked as typed (`py.typed`), so type checkers read the hints in your
own code too. The library itself is not yet clean under `mypy`.

### Build the documentation

[Sphinx](https://www.sphinx-doc.org) makes the guide from this README and the
quick reference, and the API pages from the docstrings, so there is no page to
edit by hand. The two pictures at the top of this page are drawn during that
build, by the code of [Quick start](#quick-start) and of
[Write a mission for an underwater vehicle](#write-a-mission-for-an-underwater-vehicle). A new section of the README goes in the list of pages of
[`docs/conf.py`](docs/conf.py).

```bash
pip install -e ".[docs]"
```

```bash
sphinx-build -W -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html`. CI fails on a warning, and so does
[Read the Docs](https://readthedocs.org), which builds the same pages as
[`.readthedocs.yaml`](.readthedocs.yaml) says.

### Layout

| Path | Content |
|---|---|
| [`msspy/`](msspy) | Python package: [`msspy.library`](msspy/library), [`msspy.gnc`](msspy/gnc), [`msspy.craft`](msspy/craft), [`msspy.ins`](msspy/ins), [`msspy.hydro`](msspy/hydro), [`msspy.fdi`](msspy/fdi), [`msspy.examples`](msspy/examples) and [`msspy.demos`](msspy/demos.py) |
| [`msspy/craft/*_sim.py`](msspy/craft) | The simulations, by kind of vehicle; those of navigation are in [`msspy/ins/sim.py`](msspy/ins/sim.py) |
| [`msspy/craft/__init__.py`](msspy/craft/__init__.py) | The command line of the simulations, examples and demos |
| [`msspy/__main__.py`](msspy/__main__.py) | The entry point of `python -m msspy` |
| [`upstream/MSS/`](https://github.com/cybergalactic/MSS) | Original MSS, a git submodule pinned to one commit |
| [`porting.toml`](porting.toml) | Which upstream files are ported, and at which version |
| [`notebooks/`](notebooks) | The notebook to try online |
| [`docs/`](docs), [`.readthedocs.yaml`](.readthedocs.yaml) | The documentation and how Read the Docs builds it |
| [`binder/`](binder), [`.devcontainer/`](.devcontainer) | The environments of Binder and GitHub Codespaces |
| [`tests/golden/`](tests/golden) | Reference outputs generated by running the originals in GNU Octave |
| [`tests/toolbox/`](tests/toolbox) | Reference outputs that need a MATLAB toolbox; [`generate.m`](tests/toolbox/generate.m) records them, and CI does not run it |
| [`tools/upstream_status.py`](tools/upstream_status.py) | Lists upstream changes that affect the port |
| [`tools/check_install.py`](tools/check_install.py) | Checks an installed wheel |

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

### Release a version

Every pull request builds the wheel and the source archive, then installs the
wheel on Linux, Windows and macOS and checks it with
[`tools/check_install.py`](tools/check_install.py). The `dist` artifact of the
`package` run holds both files. To build them on your computer:

```bash
pip install build && python -m build
```

Before the first release, once:

1. Settle the name on PyPI. Another account holds `msspy`: either obtain that
   name from PyPI, or change `name` in [`pyproject.toml`](pyproject.toml).
2. On PyPI, add a
   [trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for the name: owner `Gjacquenot`, repository `MSSpy`, workflow
   `package.yml`, environment `pypi`. No token is stored.

Then, for each version:

1. Set `__version__` in [`msspy/__init__.py`](msspy/__init__.py) and merge.
2. Publish a GitHub release with the tag `v` followed by that version, such as
   `v0.1.0`. The workflow runs the tests again, then uploads to PyPI.

PyPI does not let a version be uploaded again, so check the artifact first.

## Status of the port

284 of the 299 `.m` files of MSS are ported, at upstream commit `cf36e67`. These
15 are not:

- `GNC`: `controlMethod` (a dialog), `isoctave` and the 6 files of `obsolete`
- `CRAFT`: `shipsOrient` (a plotting fragment)
- `mssExamples`: `displayMfileHeader`
- the two `Contents.m`, `mssCraft`, `mssHelp` and `mssPath`, which list files and
  set up the MATLAB path

The one Python script of MSS, `mssExamples/python/exOptimalTrajectoryCasadi.py`,
is not part of this package either.

## How to cite

If you use MSSpy in scientific publications, please cite both the original Marine
Systems Simulator (MSS) by Fossen (2026) and its Python port, MSSpy, by
Jacquenot (2027).

```bibtex
@software{Fossen2026_MSS,
  author = {Fossen, Thor I.},
  title  = {Marine Systems Simulator ({MSS})},
  year   = {2026},
  url    = "https://github.com/cybergalactic/MSS"
}

@software{Jacquenot2027_MSSpy,
  author = {Jacquenot, Guillaume},
  title  = {{MSSpy}: Python Port of the Marine Systems Simulator ({MSS})},
  year   = {2027},
  url    = "https://github.com/Gjacquenot/MSSpy"
}
```

If you use [`msspy.fdi`](msspy/fdi), the port of the FDI toolbox, also cite:

> Perez, T. and T. I. Fossen (2009). A Matlab Tool for Parametric Identification of Radiation-Force Models of Ships and Offshore Structures. *Modeling, Identification and Control*, 30(1), 1-15. https://doi.org/10.4173/mic.2009.1.1

## License

MIT, see [LICENSE](LICENSE). As with MSS, use it at your own risk: it comes
without warranty, and you are responsible for validating its results.
