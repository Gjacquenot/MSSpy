# MSSpy Quick Reference

The Python counterpart of the
[MSS Quick Reference](https://github.com/cybergalactic/MSS/blob/master/MSS%20Quick%20Reference.md),
with the same sections. Names are those of MATLAB. Each block of Python code is
a list of imports that you can copy. See the [README](README.md) to install
`msspy`.

Angles are in radians unless stated otherwise. A function returns its results
instead of saving files or drawing figures. Helper functions and result types are
not listed.

```bash
msspy              # list the simulations, examples and demos
```

```bash
msspy NAME         # run one of them and draw its figures
```

```bash
msspy NAME --help  # its options
```

Plotting needs Matplotlib: `pip install matplotlib`. Each plot function is in the
module of the function whose data it draws.

## Table of Contents
- [CRAFT](#craft-m-files)
  - [Craft simulators](#craft-simulators)
  - [Craft models](#craft-models)
- [GNC](#gnc-m-files)
- [LIBRARY](#library-m-files)
  - [Modeling](#modeling)
  - [Kinematics](#kinematics)
  - [Environment](#environment)
  - [Ship maneuvers and visualization](#ship-maneuvers-and-visualization)
  - [Motion sickness](#motion-sickness)
  - [Transformations](#transformations)
  - [Numerical methods](#numerical-methods)
  - [Signal filters](#signal-filters)
  - [Plotting](#plotting)
- [INS](#ins-m-files)
  - [INS error-state Kalman filter (ESKF) simulators](#ins-error-state-kalman-filter-eskf-simulators)
  - [Functions](#functions)
- [MSS Demos](#mss-demos-m-files)
- [MSS Examples](#mss-examples-m-files)
- [HYDRO](#hydro)
  - [Processing of data from hydrodynamic codes](#processing-of-data-from-hydrodynamic-codes-m-files)
  - [Capytaine integration](#capytaine-integration)
  - [Vessel data](#vessel-data-mat-files-for-hydrodynamic-simulation)
  - [Hydrodynamics](#hydrodynamics-m-files)
  - [Hydrodynamic utilities](#hydrodynamic-utilities-m-files)
  - [WAMIT geometry utilities](#wamit-geometry-utilities-m-files)
- [Frequency-domain identification (FDI) of radiation models](#frequency-domain-identification-fdi-of-radiation-models-m-files)
  - [FDI demos](#fdi-demos)
  - [Utils](#utils)

---

## CRAFT (m-files)

### Craft simulators

Each simulator returns a dictionary of time series. `T_final` (s) is its first
argument. `plotSIMname(data)`, in the same module, draws the figures of the
MATLAB script.

```python
from msspy.craft.auv_sim import (
    SIMdsrv,  # depth control of the DSRV with successive-loop closure
    SIMlauvMarie,  # LAUV Marie with currents, waves, depth and heading control, 3-D ALOS
    SIMnpsauv,  # NPS AUV with PID autopilots, and path following with 3-D ALOS
    SIMremus100,  # REMUS 100 with depth and heading autopilots, and 3-D ALOS
)
from msspy.craft.hydrovessel_sim import SIMhydroVessel  # simulate a vessel MAT-file
from msspy.craft.rov_sim import (
    SIMblueROV2,  # BlueROV2: depth control, ALOS and T200 thruster allocation
    SIMblueROV2Heavy,  # BlueROV2 Heavy: eight-thruster allocation in all six axes
)
from msspy.craft.ship_sim import (
    SIMclarke83,  # generic ship given by L, B and T under PD heading control
    SIMcontainer,  # container and Lcontainer under PD control
    SIMfrigate,  # frigate with a PID heading autopilot
    SIMmariner,  # mariner with heading control, or 2-D LOS path following
    SIMnavalvessel,  # navalvessel under PD control
    SIMnorthernClipper,  # Northern Clipper under DP control
    SIMosv,  # osv under nonlinear DP control with constrained allocation
    SIMsemisub,  # semisubmersible under DP (PID) control
    SIMtanker,  # tanker under PID heading control
    SIMzeefakkel,  # zeefakkel with a PID heading autopilot
)
from msspy.craft.snake_sim import SIMeelume  # snake robot: pose and joint control
from msspy.craft.uav_sim import SIMskywalkerX8  # Skywalker X8 along four waypoints
from msspy.craft.usv_sim import (
    SIMotter,  # Otter with currents, waves, heading control or path following
    SIMsurveyUSV,  # station keeping of the survey USV, without and with a gyro
)
```

`SIMhydroVessel` takes the settings of `hydroVesselConfig`, which replace the
setup window of MATLAB. On the command line, `--vessel` picks the data file:

```bash
msspy SIMhydroVessel --vessel tanker.mat
```

`SIMeelume(10)` and `SIMskywalkerX8(10)` are short runs.

### Craft models

A model returns the time derivative of its state, mostly as `(xdot, U)`. The
docstring of each one gives its state and input vectors.

```python
from msspy.craft.auv import (
    DSRV,  # Deep Submergence Rescue Vehicle, L = 5.0 m
    lauvMarie,  # seakeeping and maneuvering model of LAUV Marie
    npsauv,  # Naval Postgraduate School AUV, L = 5.3 m
    remus100,  # REMUS 100 AUV, L = 1.6 m
)
from msspy.craft.hydrovessel import hydroVessel  # 6-DOF model of a vessel structure
from msspy.craft.rov import (
    blueROV2,  # 6-DOF BlueROV2 with a six-thruster input matrix
    blueROV2Heavy,  # 6-DOF BlueROV2 Heavy with eight thrusters
)
from msspy.craft.semisub import rig  # semisubmersible mass-damper-spring model
from msspy.craft.ship import (
    clarke83,  # linear maneuvering model from (L, B, T), Clarke et al. (1983)
    container,  # high-speed container ship with roll, L = 175 m
    frigate,  # autopilot model of a frigate, L = 100 m
    Lcontainer,  # linearized container ship with roll
    mariner,  # Mariner class vessel, L = 160 m
    navalvessel,  # multipurpose naval vessel, L = 51.5 m
    northernClipper,  # linear DP model, L = 76.2 m
    osv,  # offshore supply vessel, L = 83.0 m
    tanker,  # course-unstable tanker in shallow water, L = 304.8 m
    tankerSteering,  # steering gains of the tanker, for autopilot design
    zeefakkel,  # recreational craft, L = 45 m
)
from msspy.craft.snake import (
    eelume,  # nine-link underwater snake robot with twelve thrusters
    eelumeJointKinematics,  # joint kinematics of the robot
    eelumeLinkPoses,  # pose of each link
    eelumeThrusterMatrix,  # thruster configuration matrix
)
from msspy.craft.uav import skywalkerX8  # 6-DOF flying-wing UAV, 2.10 m wingspan
from msspy.craft.usv import (
    otter,  # 6-DOF Otter USV from MSS-Capytaine data, L = 2.0 m
    otter_legacy,  # first-principles Otter model
    surveyUSV,  # survey USV in surge, sway and yaw
)
```

For `remus100`, `npsauv`, `lauvMarie`, `blueROV2` and `blueROV2Heavy`, the
current inputs are the horizontal speed `Vc`, the NED azimuth `betaVc` and the
positive-down NED velocity `vD_c`.

## GNC (m-files)

```python
from msspy.gnc.allocation import allocPseudoinverse  # unconstrained allocation
from msspy.gnc.control import (
    headingAutopilot,  # PID heading control with a reference model (an object)
    integralSMCheading,  # integral sliding mode heading control (an object)
    lqtracker,  # LQ tracker gain matrices of an LTI system
    PIDnonlinearMIMO,  # nonlinear MIMO PID for dynamic positioning (an object)
)
from msspy.gnc.guidance import (
    addIntermediateWaypoints,  # more points along the waypoint legs
    ALOS3D,  # ALOS guidance for heading and pitch in 3-D (an object)
    ALOSpsi,  # ALOS guidance for heading in 2-D (an object)
    crosstrack,  # path-tangential origin and cross-track error of a target
    crosstrackWpt,  # cross-track error of a straight leg
    crosstrackWpt3D,  # along-, cross- and vertical-track errors in 3-D
    ILOSpsi,  # ILOS guidance for heading in 2-D (an object)
    LOSchi,  # LOS guidance for course in 2-D (an object)
    Waypoints,  # the wpt structure: Waypoints(x=..., y=..., z=...)
)
from msspy.gnc.navigation import EKF_5states  # predict SOG, COG and course rate
from msspy.gnc.nomoto import nomoto  # Bode data of 1st- and 2nd-order Nomoto models
from msspy.gnc.paths import (
    ALOSpsiHermite,  # cross-track error and LOS angle to a Hermite spline
    getPathSignals,  # a hybrid path and its derivatives
    hermiteSpline,  # cubic Hermite spline through waypoints
    hybridPath,  # coefficients of the sub-paths between waypoints
    order3,  # path of cubic polynomials
    order5,  # path of 5th-order polynomials
    projectToPath,  # orthogonal projection of a position onto a sampled path
)
from msspy.gnc.reference_models import (
    LOSobserver,  # desired LOS angle and rate from a LOS command (an object)
    refModel,  # third-order reference model
    refModelPolyExp,  # polynomial or exponential transition between two values
)
from msspy.gnc.utils import (
    displayVesselStructure,  # print the fields of a vessel structure
    rangeCheck,  # check that values lie within inclusive limits
    sat,  # symmetric saturation
    satlim,  # asymmetric saturation
)
```

The functions marked "an object" keep state between samples, where MATLAB uses
persistent variables. Create one for each run, then call it at each step:

```python
from msspy.gnc.control import headingAutopilot

controller = headingAutopilot()
tauN = controller(0.1, 0.0, 0.0, 0.1, 1e7, 0.1, 1.0, 0.05)
```

Not ported: `controlMethod`, `displayVesselStructure`, `isoctave`.

## LIBRARY (m-files)

### Modeling

```python
from msspy.library.constants import mssConstants  # physical constants
from msspy.library.modeling import (
    addedMassSurge,  # added mass in surge, Söding (1982)
    coeffLiftDrag,  # lift and drag coefficients against angle of attack
    crossFlowDrag,  # cross-flow drag from strip theory
    Dmtrx,  # 6x6 linear damping matrix
    forceLiftDrag,  # lift and drag forces against angle of attack
    GM_surfaced2submerged,  # GM_T and BM_T of an AUV diving from the surface
    Gmtrx,  # 6x6 spring stiffness matrix
    gRvect,  # restoring forces, from Euler angles or a quaternion rotation
    gvect,  # restoring forces, from Euler angles
    imlay61,  # added mass and Coriolis matrices of a prolate spheroid
    m2c,  # Coriolis-centripetal matrix from the inertia matrix
    rbody,  # MRB and CRB of a general body
    spheroid,  # MRB and CRB of a prolate spheroid
    thrConfig,  # thruster configuration matrix
    wageningen,  # thrust and torque coefficients of B-series propellers
    XuuITTC,  # surge resistance coefficient by the ITTC method
)
from msspy.library.periods import vesselPeriods  # periods and damping of a vessel
```

### Kinematics

```python
from msspy.library.kinematics import (
    ecef2llh,  # longitude, latitude and height from ECEF positions
    euler2q,  # unit quaternion from Euler angles
    eulerang,  # Euler angle transformation matrices J, Rzyx and Tzyx
    flat2llh,  # longitude, latitude and height from flat-earth positions
    llh2ecef,  # ECEF positions from longitude, latitude and height
    llh2flat,  # flat-earth positions from longitude, latitude and height
    q2euler,  # Euler angles from a unit quaternion
    quatern,  # unit quaternion transformation matrix J
    quatprod,  # quaternion product
    quest,  # rotation matrix and quaternion between two sets of vectors
    quest6dof,  # 6-DOF pose from three marker positions
    R2euler,  # Euler angles from a rotation matrix
    Rll,  # rotation matrix for longitude and latitude
    Rquat,  # unit quaternion rotation matrix
    Rzyx,  # Euler angle rotation matrix
    Tquat,  # unit quaternion attitude transformation matrix
    Tzyx,  # Euler angle attitude transformation matrix
)
from msspy.library.modeling import modalFromMDG  # modes of a linear 6-DOF model
```

### Environment

```python
from msspy.library.currents import oceanCurrents  # constant or stochastic current
from msspy.library.wave_response import (
    spheroidRAO,  # 6-DOF RAOs of a submerged spheroid in waves
    waveDriftRAO,  # 2nd-order mean drift in surge, sway and yaw
    waveEncounterPhase,  # accumulated encounter phase during maneuvers
    waveForceRAO,  # 1st-order wave loads and elevation
    waveInitialization,  # spectrum, RAOs and phases before a simulation
    waveMotionRAO,  # wave-frequency position, velocity and acceleration
    waveresponse345,  # heave, roll and pitch of a ship in regular waves
)
from msspy.library.wave_spectra import (
    encounter,  # encounter frequency
    torsetSpectrum,  # Torsethaugen double-peaked spectrum
    waveDirectionalSpectrum,  # directional spectrum with a spreading function
    waveSpectrum,  # wave spectra
)
from msspy.library.wind import (
    blendermann94,  # wind forces and coefficients, Blendermann (1994)
    hs2vw,  # wind speed equivalent to a significant wave height
    isherwood72,  # wind forces and coefficients, Isherwood (1972)
    vw2hs,  # significant wave height from a wind speed
)
```

### Ship maneuvers and visualization

```python
from msspy.library.animation import animateShip  # a ship moving along a path
from msspy.library.maneuvering import (
    pullout,  # pullout maneuver
    turncircle,  # turning circle
    zigzag,  # zigzag maneuver of 3-DOF models
    zigzag6dof,  # zigzag maneuver of 6-DOF models
)
```

The simulations with an animation have `animateSIMname` beside `SIMname`:
`animateSIMclarke83`, `animateSIMnavalvessel` and `animateSIMeelume`.

### Motion sickness

```python
from msspy.library.motion_sickness import (
    HMmsi,  # O'Hanlon and McCauley (1974) motion sickness incidence
    ISOmsi,  # ISO 2631-3 (1997) motion sickness limits
)
```

### Transformations

```python
from msspy.gnc.utils import (  # the factors of conversion.m
    D2R,  # degrees to radians
    KNOTS2MS,  # knots to m/s
    MS2KNOTS,  # m/s to knots
    R2D,  # radians to degrees
)
from msspy.library.kinematics import (
    Hmtrx,  # 6x6 system transformation matrix H
    Smtrx,  # 3x3 vector skew-symmetric matrix S
    ssa,  # smallest signed angle: [-pi, pi), or [-180, 180) with unit="deg"
    vex,  # a = vex(S(a)), where S is a skew-symmetric matrix
)
```

### Numerical methods

```python
from msspy.library.numerical_methods import (
    euler2,  # one step of Euler's method
    expm_squaresPade,  # matrix exponential by Pade approximation
    expm_taylor,  # matrix exponential by Taylor series
    invQR,  # matrix inverse by QR factorization
    rk4,  # one step of the 4th-order Runge-Kutta method
)
```

### Signal filters

```python
from msspy.library.signal_filters import (
    highPassFilter,  # first-order high-pass filter
    lowPassFilter,  # first-order low-pass filter
    makeIntegrator,  # stateful discrete-time integrator
    makeLowPass,  # stateful first-order low-pass filter
    notchFilter,  # second-order notch filter
    sawToothWave,  # sawtooth signal, for testing
    waveFreqObserver,  # wave encounter frequency estimator
)
```

### Plotting

The helpers that the plot functions share.

```python
from msspy.library.plotting import (
    displayVehicleData,  # a window with the particulars and photo of a vehicle
    figures,  # collect figures, then save them at 300 dpi and show them
    legend,  # legend at the upper right
    limit_lines,  # horizontal lines at +value and -value
    panel,  # add a subplot with its title and axis labels
    sea_state,  # wave direction, height and peak frequency, for a title
    stack,  # one signal per row
    straight_lines_and_circles,  # waypoint legs and switching circles
    wave_spectrum,  # the wave spectrum and its peak frequency
)
```

## INS (m-files)

### INS error-state Kalman filter (ESKF) simulators

```python
from msspy.ins.sim import (
    SIMaidedINSeuler,  # aided INS with Euler angles
    SIMaidedINSheave,  # aided INS in heave with pressure measurements
    SIMaidedINSquat,  # aided INS with unit quaternions (MEKF)
    SIMquatMEKF,  # quaternion MEKF attitude observer for a 9-DOF IMU
    SIMquatObserver,  # nonlinear quaternion attitude observer for a 9-DOF IMU
)
```

### Functions

```python
from msspy.ins.attitude import (
    acc2rollpitch,  # static roll and pitch from specific force
    magneticField,  # NED magnetic field of different cities
    quatMEKF,  # MEKF quaternion attitude observer
    quatObserver,  # nonlinear quaternion attitude observer
    staticRollPitchYaw,  # static roll, pitch and heading from an IMU
)
from msspy.ins.filters import (
    ins_ahrs,  # ESKF aided by position and AHRS
    ins_euler,  # ESKF aided by position and yaw angle
    ins_heave,  # heave ESKF aided by pressure
    ins_mekf,  # ESKF aided by position and magnetic field
    ins_mekf_psi,  # ESKF aided by position and yaw angle, with quaternions
)
from msspy.ins.functions import gravity  # WGS-84 gravity at a latitude
from msspy.ins.signals import insSignal  # INS signals for testing filters
```

## MSS demos (m-files)

```python
from msspy.demos import (
    KinDemo,  # Euler angle and quaternion kinematics
    ManDemo,  # maneuvering trials
    StabDemo,  # straight-line, directional and positional stability
    WaveDemo,  # wave spectra
)
```

```bash
msspy StabDemo --maneuver 1
```

## MSS examples (m-files)

An example returns its data, and `plotExName(data)`, in the same module, draws
the figures.

```python
from msspy.examples.analysis import (
    exFFT,  # encounter frequency from a time series with the FFT
    exLinspec,  # linear approximations of wave spectra
    exMDS,  # step response of a mass-damper-spring system
    exMSI,  # motion sickness incidence curves
    exNomoto,  # Bode plots of Nomoto models
    exRegularWaveEstimation,  # manual wave excitation against Capytaine RAOs
    exResonance,  # heave, roll and pitch in regular waves
)
from msspy.examples.control import (
    exFeedback,  # 1st-order system under feedback and feedforward
    exIntWindup,  # integrator windup and anti-windup
    exKT,  # Nomoto gain and time constant from a step response
    exLQFinHor,  # finite-horizon LQ tracking of a mass-damper-spring system
    exLQR,  # LQR gains of a mass-damper system
    exLQtrack,  # LQ tracking gains of a mass-damper system
    exObsCtr,  # observability and controllability of Northern Clipper
    exQuadProg,  # waypoint trajectory by quadratic programming
    exRefMod,  # reference model with damping and velocity saturation
    exSMC,  # integral sliding mode heading control
    exSTA,  # adaptive-gain super-twisting heading control
)
from msspy.examples.estimation import (
    exEKF,  # extended Kalman filter of a nonlinear system
    exEKFparameterEstimation,  # state and parameter estimation
    exINS_AHRS,  # replaced by SIMaidedINSeuler
    exINS_Euler,  # replaced by SIMaidedINSeuler
    exINS_MEKF,  # replaced by SIMaidedINSquat
    exINSwaveFilter,  # wave filtering of INS measurements
    exKalmanWavefilterAutopilot,  # Kalman wave filtering and heading control
    exKF,  # discrete-time Kalman filter
    exOtterEKF,  # five-state EKF and course control of the Otter
    exPassiveObs,  # loop transfer function of the passive observer
    exPassiveWavefilterAutopilot,  # passive wave filtering and heading control
    exPassiveWavefilterDP,  # passive wave filtering for DP
    exQuest,  # 6-DOF pose from camera measurements
    exWaveFreqObserver,  # nonlinear wave encounter frequency observer
)
from msspy.examples.forces import (
    exWageningen,  # thrust and torque curves of a B-series propeller
    exWindForce,  # wind coefficients of Blendermann and Isherwood
)
from msspy.examples.hydrostatics import (
    exAUVHydrostatics,  # hydrostatics of a cylinder-shaped AUV
    exBoxShapedShip,  # GM and periods of a box-shaped ship
    exLoadCondition,  # periods against draft and metacentric height
    exPlotGM,  # GM_T and BM_T of an AUV diving
    exShipHydrostatics,  # hydrostatics of a ship
)
from msspy.examples.maneuvering import (
    exManeuveringModel,  # maneuvering model from A(w), B(w) and a wave spectrum
    exPullout,  # pullout of two ships
    exRRD1,  # roll and sway-yaw transfer functions
    exRRD2,  # rudder-roll damping
    exRRD3,  # inverse response in roll
    exTurnCircle,  # turning circle of two ships
    exZigZag,  # zigzag of two ships and the REMUS 100
)
from msspy.examples.paths import (
    exHermiteWaypoints,  # Hermite and MAKIMA paths through waypoints
    exHybridPath,  # hybrid path through waypoints
    exPathGen,  # path of cubic polynomials
    exSpline,  # cubic Hermite spline
)
from msspy.examples.vehicle_control import (
    exMovingMass,  # AUV pitch control with a moving mass
    exUSVgyrostab,  # gyro stabilizer of a USV
    exWOPC,  # weather optimal positioning of Northern Clipper
)
from msspy.examples.waves import (
    exPlotRAO,  # motion and force RAOs
    exWaveForceRAO,  # wave forces from force RAOs
    exWaveMotionRAO,  # ship motions from motion RAOs
)
```

As in MSS, the `exINS_*` functions only name the `SIMaidedINS*` simulator above
that replaced them.

## HYDRO

### Processing of data from hydrodynamic codes (m-files)

```python
from msspy.hydro.statespace import vessel2ss  # fluid-memory state-space models
from msspy.hydro.wamit import (
    readWamitMeanDrift,  # read the mean drift forces of WAMIT
    wamit2vessel,  # import WAMIT output into a vessel structure
)
from msspy.hydro.wamit_config import config_parameters  # FPSO, semisub and tanker
```

The vessel structure is a dictionary. `computeManeuveringModel` returns a copy
with `powerBased`, `M`, `D` and `G`. Nothing is written to a file:

```python
from msspy.hydro.maneuvering import computeManeuveringModel
from msspy.hydro.vessels import loadVessel

vessel = computeManeuveringModel(loadVessel("tanker.mat"))
print(vessel["powerBased"]["Bv"])
```

### Capytaine integration

[MSS-Capytaine](https://github.com/cybergalactic/MSS-Capytaine) is a separate
tool that exports vessel structures from the Capytaine solver. `loadVessel`
reads its MAT-files, and `checkHydroVessel` reports problems in them.

### Vessel data (mat-files for hydrodynamic simulation)

`loadVessel(name)` reads a bundled file by its name, or your own file by its
path. The bundled files are:

```text
blueROV2.mat       Capytaine data of the BlueROV2
blueROV2Heavy.mat  Capytaine data of the BlueROV2 Heavy
fpso.mat           WAMIT data of an FPSO
LAUV_marie.mat     Capytaine data of LAUV Marie
otter_80kg.mat     Capytaine data of the Otter, 80 kg load condition
remus100.mat       data of the REMUS 100
s175.mat           Capytaine data of the S175 container ship
semisub.mat        WAMIT data of a semisubmersible
supply.mat         Capytaine data of a supply vessel
surveyUSV.mat      data of the survey USV
tanker.mat         WAMIT data of a tanker
testShip.mat       Capytaine data of a synthetic test ship
```

`exManeuveringModel` also has its own `s175_speedDependent.mat`. Not bundled:
`tanker_capytaine`, `otter_55kg` and `wigley`, and the `*ABC.mat` files, whose
models `vessel2ss` computes.

### Hydrodynamics (m-files)

```python
from msspy.hydro.check import checkHydroVessel  # check a vessel file
from msspy.hydro.config import hydroVesselConfig  # settings of SIMhydroVessel
from msspy.hydro.drag import (
    cylinderDrag,  # 2-D drag coefficient of a cylinder
    Hoerner,  # 2-D cross-flow coefficient of Hoerner
)
from msspy.hydro.maneuvering import computeManeuveringModel  # A_eq, B_eq and Bv
from msspy.hydro.periods import DPperiods  # periods of a vessel under DP
from msspy.hydro.plots import (
    plotAB_eq,  # A or B with its equivalent value
    plotABC,  # A, B or C against frequency and speed
    plotBv,  # potential and viscous damping
    plotHydroVesselData,  # all the data of a vessel
    plotRAO,  # motion and force RAOs at chosen headings
    plotTF,  # RAOs, one figure per degree of freedom
    plotWD,  # mean wave-drift coefficients
)
from msspy.hydro.vessels import (
    displayHydroData,  # print the particulars and M, D and G
    loadVessel,  # load a vessel structure
)
```

Each plot function takes a vessel and returns its figures by number. `plotBv` and
`plotAB_eq` need one that `computeManeuveringModel` returned:

```python
from msspy.hydro.maneuvering import computeManeuveringModel
from msspy.hydro.plots import plotBv
from msspy.hydro.vessels import loadVessel

vessel = computeManeuveringModel(loadVessel("supply.mat"))
figures = plotBv(vessel, basename="out/supply")
```

### Hydrodynamic utilities (m-files)

```python
from msspy.hydro.identification import (
    ABCtransform,  # complete hydrodynamic matrices in MSS axes
    imp2svd,  # singular values of the Hankel matrix of an impulse response
    invfreqs,  # fit a transfer function to a frequency response
    retardation,  # radiation retardation function from damping data
    retardation2ss,  # state-space model of a retardation function
)
from msspy.hydro.plots import (
    plot_speedterms,  # speed-dependent A and B
    plotAterms,  # retardation functions and their fits
)
```

### WAMIT geometry utilities (m-files)

```python
from msspy.hydro.gdf import (
    gdf2body,  # move a GDF file to the CG and set its gravity
    gdf_edit,  # close the waterline curve of a GDF file
    gdf_waterline,  # cut a GDF file at a draft
    plot_panel,  # add one panel to 3-D axes
    plot_tecplot,  # plot a Tecplot panel file
    plot_wamitgdf,  # plot a GDF file and its waterline points
    plot_wamitidf,  # plot the free-surface panels of an IDF file
    plotGdf2body,
    plotGdf_edit,
    plotGdf_waterline,
    read_gdf,  # read a low-order GDF file
)
```

File names can be given without their suffix. `gdf2body`, `gdf_edit` and
`gdf_waterline` write a new file and return its panels, which the function of the
same name with `plot` draws. Only low-order GDF files are read: those of the FPSO
and the semisubmersible in MSS describe the hull with patches.

## Frequency-domain identification (FDI) of radiation models (m-files)

### FDI demos

```python
from msspy.fdi.demos import (
    Demo_FDIRadMod_NA,  # without the infinite-frequency added mass
    Demo_FDIRadMod_WA,  # with the infinite-frequency added mass
)
```

### Utils

```python
from msspy.fdi.radiation import (
    EditAB,  # select the frequencies and remove outliers
    FDIRadMod,  # identify the transfer function of one coupling
    ident_retardation_FD,  # parametric radiation model K(s) = P(s)/Q(s)
    ident_retardation_FDna,  # the same without the infinite-frequency added mass
)
from msspy.hydro.identification import fit_siso_fresp  # fit a SISO transfer function
```
