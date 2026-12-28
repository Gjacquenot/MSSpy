# pyMSS

An **unofficial** Python port of the [Marine Systems Simulator (MSS)](https://github.com/cybergalactic/MSS),
a MATLAB/Octave library by Thor I. Fossen for marine control systems. This
project is not affiliated with or endorsed by the MSS author.

- Distribution name: `pymss-marine`
- Import name: `pymss_marine`

The unrelated [`pymss`](https://pypi.org/project/pymss/) package on PyPI does
music source separation, hence the different name.

**Status:** early, and nothing is published on PyPI.

| Upstream | Ported | Not yet ported |
|---|---|---|
| `LIBRARY` | kinematics, modeling, environment, numerical methods, signal filters, motion sickness, constants, `vesselPeriods`, maneuvering tests, `waveresponse345` | `animateShip` (animation) |
| `GNC` | guidance, control, reference models, paths, navigation, allocation, `lqtracker`, `nomoto`, unit conversions | MATLAB dialog and printing utilities, `obsolete` |
| `HYDRO` | `wamit2vessel`, `computeManeuveringModel`, `checkHydroVessel`, `DPperiods`, `Hoerner`, `cylinderDrag`, transfer function and retardation tools, `hydroVesselConfig`, `vessel2ss`, the WAMIT `config_parameters` | GUI and plotting, GDF geometry scripts, `mss_interp2` (use SciPy), `retardation2ss` (needs a MATLAB toolbox) |
| `CRAFT` | `DSRV`, `remus100`, `npsauv`, merchant and naval ships, `rig`, `otter_legacy`, `surveyUSV`, `skywalkerX8`, `osv`, `otter`, `lauvMarie`, `blueROV2`, `blueROV2Heavy`, `hydroVessel`, `eelume` and its kinematics utilities, the `SIM*` simulation scripts and their figures, ship data scripts and naval vessel RAOs | animations, GUIs, `displayVehicleData` (printing), `shipsOrient` (plotting fragment) |
| `INS` | `functions`, the `SIM*` simulation scripts and their figures | |
| `FDI_TOOLBOX` | `FDIRadMod`, `EditAB`, `ident_retardation_FD`, `ident_retardation_FDna`, `fit_siso_fresp`, the two demos | plots |
| `mssExamples` | all examples | `exINS_*` only refer to the `SIMaidedINS*` scripts |
| `mssDemos` | `KinDemo`, `ManDemo`, `StabDemo`, `WaveDemo` | |

`mssCraft`, `mssHelp` and `mssPath`, which list files and set up the MATLAB path,
are not ported either.

## Differences from MATLAB

- MATLAB row and column vectors are 1-D NumPy arrays; multiple outputs are tuples.
- Indices (waypoints, path samples) start at 0.
- Functions that keep `persistent` variables are classes with the same name.
  Create the object once, then call it with the MATLAB arguments. Create a new
  object where MATLAB would use `clear`.
- Functions compute and return data; they neither plot nor print. The figures of
  the `SIM*` scripts are separate functions (see [Figures](#figures)); the other
  plots are not ported, and there are no animations.
- A vessel is a dictionary with the fields of the MATLAB structure.
  `pymss_marine.hydro.vessels.loadVessel` reads a `.mat` file. The files of the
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

```python
from pymss_marine.gnc.guidance import LOSchi, Waypoints

waypoints = Waypoints(x=[0, 50, 100], y=[0, 0, 40])
guidance = LOSchi()
chi_ref, y_e = guidance(2.0, 1.0, 20.0, 10.0, waypoints)
```

## Data and small tools

| Module | Functions |
|---|---|
| `craft.ship_data` | `dataCaptPlaush`, `dataContainer`, `dataPretoria`, `dataSpirit`, `forceRAO_navalvessel` |
| `hydro.wamit_config` | `config_parameters("fpso")`, `("semisub")`, `("tanker")` |
| `gnc.nomoto` | `nomoto` |
| `library.wave_response` | `waveresponse345` |
| `fdi.demos` | `Demo_FDIRadMod_WA`, `Demo_FDIRadMod_NA` |

## Simulations

Each MSS script `SIMname.m` is a function `SIMname` that returns a dictionary of
time histories, with angles in radians. The choices of the MATLAB menus are
keyword arguments, with the same defaults.

```python
from pymss_marine.craft.auv_sim import SIMremus100

data = SIMremus100(T_final=60, ControlFlag=4, Hs=0.5)
depth = data["x"][:, 8]
```

| Module | Functions |
|---|---|
| `craft.auv_sim` | `SIMdsrv`, `SIMlauvMarie`, `SIMnpsauv`, `SIMremus100` |
| `craft.rov_sim` | `SIMblueROV2`, `SIMblueROV2Heavy` |
| `craft.ship_sim` | `SIMclarke83`, `SIMcontainer`, `SIMfrigate`, `SIMmariner`, `SIMnavalvessel`, `SIMnorthernClipper`, `SIMosv`, `SIMsemisub`, `SIMtanker`, `SIMzeefakkel` |
| `craft.usv_sim` | `SIMotter`, `SIMsurveyUSV` |
| `craft.uav_sim` | `SIMskywalkerX8` |
| `craft.snake_sim` | `SIMeelume` |
| `craft.hydrovessel_sim` | `SIMhydroVessel` |
| `ins.sim` | `SIMaidedINSeuler`, `SIMaidedINSheave`, `SIMaidedINSquat`, `SIMquatMEKF`, `SIMquatObserver` |

## Figures

`pymss_marine.plotting` draws, with Matplotlib, the figures of every `SIM*`
script. It is an optional dependency:

```bash
pip install -e ".[plot]"
```

Each function `plotSIMname` takes the dictionary that `SIMname` returns:

```python
from pymss_marine.craft.auv_sim import SIMremus100
from pymss_marine.plotting import plotSIMremus100

data = SIMremus100()
figures = plotSIMremus100(data, basename="out/remus100", display=False)
```

- `basename` saves figure number `n` as `<basename>_fig<n>.png` at 300 dpi.
- `display` (default `True`) opens the figure windows.
- The result is a dictionary of Matplotlib figures, with the MATLAB figure
  numbers as keys.

The curves are those of MATLAB. Colors differ, legends are added where several
curves share a panel, and the photo and particulars windows of the vehicle and
the ship images are left out.

[`scripts/`](scripts) has one program per simulation, `run_SIMname.py`, which
runs it and draws its figures. The settings of the MATLAB menus are written in
the script. All scripts take the same options:

```bash
python scripts/run_SIMblueROV2Heavy.py
```

```bash
python scripts/run_SIMmariner.py --T-final 600 --basename out/mariner --no-display
```

The BlueROV2 scripts use the random numbers of MATLAB's `rng(1)`, so the waves
are those of MATLAB.

## Examples

Each script `exName.m` of `mssExamples` is a function `exName` that returns what
the script plots or prints, with angles in radians. Nothing is plotted.

```python
from pymss_marine.examples.control import exSMC

data = exSMC(flag=2)
heading = data["psi"]
```

| Module | Functions |
|---|---|
| `examples.estimation` | `exEKF`, `exEKFparamterEstimation`, `exINSwaveFilter`, `exKF`, `exKalmanWavefilterAutopilot`, `exOtterEKF`, `exPassiveObs`, `exPassiveWavefilterAutopilot`, `exPassiveWavefilterDP`, `exQuest`, `exWaveFreqObserver` |
| `examples.control` | `exFeedback`, `exIntWindup`, `exKT`, `exLQFinHor`, `exLQR`, `exLQtrack`, `exObsCtr`, `exQuadProg`, `exRefMod`, `exSMC`, `exSTA` |
| `examples.analysis` | `exFFT`, `exLinspec`, `exMDS`, `exMSI`, `exNomoto`, `exRegularWaveEstimation`, `exResonance` |
| `examples.hydrostatics` | `exAUVHydrostatics`, `exBoxShapedShip`, `exLoadCondition`, `exPlotGM`, `exShipHydrostatics` |
| `examples.paths` | `exHermiteWaypoints`, `exHybridPath`, `exPathGen`, `exSpline` |
| `examples.maneuvering` | `exManeuveringModel`, `exPullout`, `exRRD1`, `exRRD2`, `exRRD3`, `exTurnCircle`, `exZigZag` |
| `examples.vehicle_control` | `exMovingMass`, `exUSVgyrostab`, `exWOPC` |
| `examples.waves` | `exPlotRAO`, `exWaveForceRAO`, `exWaveMotionRAO` |
| `examples.forces` | `exWageningen`, `exWindForce` |
| `demos` | `KinDemo`, `ManDemo`, `StabDemo`, `WaveDemo` |

Where MATLAB asks in a prompt, menu or dialog, the choice is a keyword or
argument. The long simulations (`exManeuveringModel`, `exUSVgyrostab`, `exWOPC`)
take some tens of seconds; a shorter `T_final` speeds them up.

`exINSwaveFilter` and `exWaveFreqObserver` discretize the wave filter with
Tustin's method. MATLAB writes `'tutsin'` there, which `c2d` should reject.

Where MATLAB uses a toolbox solver, the port uses SciPy: `SIMosv` allocates
thrust with SLSQP instead of `fmincon`, and `SIMskywalkerX8` trims with least
squares instead of `fminsearch`.

## Install from source

```bash
git clone --recurse-submodules https://github.com/Gjacquenot/pyMSS.git
```

```bash
cd pyMSS && pip install -e ".[test,lint,plot]"
```

```bash
pytest
```

## Code quality

`pytest` prints a coverage report with the lines that no test runs. CI fails
below 90% coverage.

```bash
ruff check --fix
```

```bash
ruff format
```

## Layout

| Path | Content |
|---|---|
| `src/pymss_marine/` | Python package: `gnc`, `library`, `craft`, `ins`, `hydro`, `plotting` |
| `scripts/` | One program per `SIM*` simulation, with its figures |
| `upstream/MSS/` | Original MSS, a git submodule pinned to one commit |
| `porting.toml` | Which upstream files are ported, and at which version |
| `tests/golden/` | Reference outputs generated by running the originals in GNU Octave |
| `tools/upstream_status.py` | Lists upstream changes that affect the port |

## Porting a function

1. Add test cases to `tests/golden/generate.m`, then run it from the repository root:

   ```bash
   octave-cli tests/golden/generate.m
   ```

2. Write the Python function under `src/pymss_marine/`, keeping the upstream name.
3. Add a test comparing it with the generated data.
4. Add an entry to `porting.toml`.

## Following upstream

A weekly GitHub Actions job (`upstream`) compares `porting.toml` with upstream
`master` and fails when a ported file has changed. To update:

1. Move the submodule to the new commit:

   ```bash
   git submodule update --remote upstream/MSS
   ```

2. Run `octave-cli tests/golden/generate.m` and `pytest`.
3. Review each file that `tools/upstream_status.py` lists, update the Python
   code and its `blob` hash in `porting.toml`, then commit.

## License

MIT, see [LICENSE](LICENSE). Please cite MSS when using this port:

> Fossen, Thor I. (2026). *Marine Systems Simulator (MSS)* [Computer software]. https://github.com/cybergalactic/MSS
