% Reference data for the models that load vessel files. Run by generate.m.
1;  % marks this file as a script, not a function

function vessel = load_vessel(file)
  data = load(resolveHydroVesselFile(file), 'vessel');
  vessel = data.vessel;
end

% computeManeuveringModel, keeping only the fields it computes
function out = maneuvering_model(file, varargin)
  vessel = computeManeuveringModel(load_vessel(file), varargin{:});
  out = struct('A_eq', vessel.powerBased.A_eq, 'B_eq', vessel.powerBased.B_eq, ...
      'Bv', vessel.powerBased.Bv, 'T_126', vessel.powerBased.T_126, ...
      'M', vessel.M, 'Minv', vessel.Minv, 'G', vessel.G, 'D', vessel.D);
end
record(outdir, 'maneuvering_model', 1, ...
       {{'supply.mat', 1.0}, {'supply.mat', 0.6, [6 3 4], [0 0.2 0.1]}, ...
        {'otter_80kg.mat', 3.0, [5 0.5 1], [0 0.2 0.1]}, ...
        {'LAUV_marie.mat', 1.0, [50 5 5 5], [0.2 0.2]}, ...
        {'blueROV2.mat', 2.0}, {'blueROV2Heavy.mat', 0.8, [4 4 5 5], [0.1 0.3]}});

q = [0.3; -0.2; 0.25; 0.1; -0.15; 0.2; 4; -3; 2; 0.2; -0.1; 0.8];
q2 = [-0.4; 0.3; -0.1; -0.2; 0.1; -0.3; 1; 2; 3; -0.4; 0.3; -2];
tau = [10; -5; 8; 1; -2; 3];

% vessel is left out of the outputs, except for its damping matrix
function [xdot, D] = lauv_case(varargin)
  [xdot, vessel] = lauvMarie(varargin{:});
  D = vessel.D;
end
record(outdir, 'lauv_case', 2, ...
       {{q, tau, 0.4, 0.8, 0.1}, {q2, tau, 0.2, -1, 0, 2.5}, {q, tau, 0, 0, 0, []}});

function [xdot, D, B] = rov_case(model, varargin)
  [xdot, vessel, B] = feval(model, varargin{:});
  D = vessel.D;
end
record(outdir, 'rov_case', 3, ...
       {{'blueROV2', q, tau, 0.4, 0.8, 0.1}, {'blueROV2', q2, tau, 0.2, -1, 0, 2.5}, ...
        {'blueROV2Heavy', q, tau, 0.4, 0.8, 0.1}, {'blueROV2Heavy', q2, tau, 0.2, -1, 0, 2.5}});

function [xdot, U, M, thrusters, D] = osv_case(varargin)
  [xdot, U, M, thrusters, vessel] = osv(varargin{:});
  D = vessel.D;
end
ui = [80; -60; 100; 120; 0.3; -0.7];
record(outdir, 'osv_case', 5, ...
       {{q, ui, 0.4, 0.8}, {q2, -ui, 0.2, -1, 2}, {q, ui}, {[], []}});

record_sequences(outdir, 'otter', 6, ...
    {{{q, [60; 80], 25, [0.05; 0; -0.35], 0.3, 0.8}, ...
      {q2, [-200; 200], 10, [-0.1; 0.1; -0.2]}, ...
      {q, [30; -40], 0, [0; 0; 0]}}});

% hydroVessel with a few variations of the loaded data
function xdot = hydro_case(file, variant, x, tau, Vc, betaVc)
  vessel = load_vessel(file);
  if strcmp(vessel.main.name, 'supply')
    vessel = computeManeuveringModel(vessel, 1.0);
  else
    vessel = computeManeuveringModel(vessel, 1.0, [50 5 5 5], [0.2 0.2]);
  end
  vessel.kappa_4 = 5;
  vessel.kappa_5 = 3;
  vessel.kappa_6 = 1;
  switch variant
    case 'waterline'
      vessel.hydrodynamic_reference = 'Waterline';
      vessel.r_bG = [-3; 0; -1.5];
    case 'semisub'
      vessel.main.name = 'semisub';
    case 'no_C_B'
      vessel.main = rmfield(vessel.main, 'C_B');
  end
  xdot = hydroVessel(x, tau, vessel, Vc, betaVc);
end
record(outdir, 'hydro_case', 1, ...
       {{'supply.mat', '', q, tau, 0.4, 0.8}, {'supply.mat', 'waterline', q2, tau, 0.2, -1}, ...
        {'supply.mat', 'semisub', q, tau, 0.4, 0.8}, {'supply.mat', 'no_C_B', q2, tau, 0, 0}, ...
        {'LAUV_marie.mat', '', q, tau, 0.4, 0.8}});

% Wave loads on the data of a real vessel
addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
function out = vessel_waves(file, raoType)
  rand('reset');
  environment = struct('Hs', 2.5, 'w0', 0.9, 'spectrumType', 'JONSWAP', ...
      'numFreqIntervals', 40, 'spreadingFlag', 1, 'numDirections', 5);
  [~, model] = waveInitialization(load_vessel(file), environment, raoType);
  out.steps = {};
  times = [0 0.7 3];
  for i = 1:numel(times)
    if strcmp(raoType, 'force')
      [tau1, zeta, model] = waveForceRAO(times(i), model, 4, 0.3, 2.0, 5);
      tau2 = waveDriftRAO(model, 0.3, 2.0, 5);
      out.steps{i} = {tau1, zeta, tau2};
    else
      [eta, nu, nudot, zeta, model] = waveMotionRAO(times(i), model, 4, 0.3, 2.0);
      out.steps{i} = {eta, nu, nudot, zeta};
    end
  end
end
record(outdir, 'vessel_waves', 1, ...
       {{'supply.mat', 'force'}, {'supply.mat', 'motion'}, {'LAUV_marie.mat', 'force'}});
rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
