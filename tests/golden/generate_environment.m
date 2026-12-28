% Reference data for LIBRARY/environment. Run by generate.m.
1;  % marks this file as a script, not a function

gamma = [-3 -1.6 -0.4 0 0.7 1.6 2.5 pi];
ship = {10, 100, 20, 600, 150, 300, 250, 2, 1};   % V_r ... M
record(outdir, 'isherwood72', 4, {{gamma, ship{:}}, {0.7, ship{:}}});
record(outdir, 'blendermann94', 5, {{gamma', 10, 160, 1200, 4, 3, 80, 1}, ...
                                    {0.7, 10, 160, 1200, 4, 3, 80, 7}, ...
                                    {2.5, 10, 160, 1200, 4, 3, 80, 15}});
record(outdir, 'hs2vw', 1, {{0.5}, {4}});
record(outdir, 'vw2hs', 1, {{5}, {20}});
record(outdir, 'encounter', 1, {{0.5, 8, [0 0.4 0.9 2]}});

W = [0 0.2 0.5 0.8 1.1 2 3.5];
record(outdir, 'waveSpectrum', 1, ...
       {{1, [0.8 0.6], W, 0}, {2, 12, W, 0}, {3, [3 8], W, 0}, {4, [3 8], W, 0}, ...
        {5, [3 8], W, 0}, {6, [10 50000], W, 0}, {7, [3 0.8 3.3], W, 0}, ...
        {7, [3 0.8 0], W, 0}, {7, [1 1.2 0], W, 0}, {7, [6 0.5 0], W, 0}, ...
        {8, [3 0.8], W, 0}, {8, [6 0.5], W, 0}});
record(outdir, 'torsetSpectrum', 1, {{2, 1.3, W}, {5, 0.9, W}, {8, 0.4, W}, {0, 1, W}, {0.5, 0.3, W}});

addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));

% Restart the random sequence, then call the function.
function [a, b, c, d, e, f] = seeded_directional(varargin)
  rand('reset');
  [a, b, c, d, e, f] = waveDirectionalSpectrum(varargin{:});
end
record(outdir, 'seeded_directional', 6, ...
       {{'Modified PM', [3 0.8], 8, 2.5, 0}, ...
        {'JONSWAP', [3 0.8 3.3], 6, 2.5, 1, 5, 0.2}, ...
        {'Torsethaugen', [3 0.8], 5, 2.5, 1, 4}});

% A small synthetic vessel with RAOs for waveInitialization and its users.
function vessel = test_vessel()
  w = [0.1 0.4 0.7 1.0 1.5 2.2 3.0]';
  headings = (0:45:315)' * pi / 180;
  vessel.main.g = 9.81;
  vessel.headings = headings;
  for dof = 1:6
    amp = zeros(numel(w), numel(headings));
    for k = 1:numel(headings)
      amp(:, k) = dof * exp(-w) * (2 + cos(headings(k)));
    end
    vessel.forceRAO.amp{dof} = amp;
    vessel.forceRAO.phase{dof} = 0.3 * dof + 0.2 * w * cos(headings');
  end
  vessel.forceRAO.w = w;
  vessel.motionRAO = vessel.forceRAO;
  drift.w = w;
  for j = 1:3
    drift.coeff{j} = j * w * (1 + sin(headings'));
  end
  vessel.drift = drift;
end

function environment = test_environment(spectrum, spreading)
  environment = struct('Hs', 2, 'w0', 0.9, 'spectrumType', spectrum, ...
      'numFreqIntervals', 12, 'spreadingFlag', spreading, 'numDirections', 4);
end

% Initialize, then advance the wave model through several time steps.
function out = wave_history(spectrum, spreading, raoType, depth)
  rand('reset');
  [environment, model] = waveInitialization(test_vessel(), ...
      test_environment(spectrum, spreading), raoType);
  out.band = environment.frequencyBand;
  out.retained = environment.retainedEnergyFraction;
  out.Omega = model.Omega;
  out.Amp = model.Amp;
  out.steps = {};
  times = [0 0.5 0.5 2 10];
  for i = 1:numel(times)
    psi = 0.1 * i;
    if strcmp(raoType, 'force')
      if isempty(depth)
        [tau1, zeta, model] = waveForceRAO(times(i), model, 3, psi, 2.0);
        tau2 = waveDriftRAO(model, psi, 2.0);
      else
        [tau1, zeta, model] = waveForceRAO(times(i), model, 3, psi, 2.0, depth);
        tau2 = waveDriftRAO(model, psi, 2.0, depth);
      end
      out.steps{i} = {tau1, zeta, tau2};
    else
      [eta, nu, nudot, zeta, model] = waveMotionRAO(times(i), model, 3, psi, 2.0);
      out.steps{i} = {eta, nu, nudot, zeta};
    end
  end
end
record(outdir, 'wave_history', 1, ...
       {{'Modified PM', 0, 'force', []}, {'JONSWAP', 1, 'force', 8}, ...
        {'Torsethaugen', 1, 'motion', []}, {'Modified PM', 1, 'motion', []}});

% spheroidRAO, thinned out to keep the reference file small
function out = spheroid_rao(a, b, zn, diffraction)
  vessel = spheroidRAO([], a, b, zn, false, diffraction);
  f = 1:11:100;
  h = 1:5:36;
  for dof = 1:6
    out.Re{dof} = vessel.forceRAO.Re{dof}(f, h);
    out.Im{dof} = vessel.forceRAO.Im{dof}(f, h);
    out.amp{dof} = vessel.forceRAO.amp{dof}(f, h);
  end
  out.addedMass = vessel.forceRAO.addedMass;
  out.w = vessel.forceRAO.w(f);
  out.headings = vessel.headings;
end
record(outdir, 'spheroid_rao', 1, {{5, 1, 10, 1}, {5, 1, 3, 0}, {1.001, 1, 4, 1}});

% Ocean currents: a sequence of calls sharing the persistent random streams
q = [0.5 0.5 0.5 0.5]';
p = struct('h', 0.5, 'mean', [0.5 1 0.1]', 'T', [10 20 30]', 'sigma', [0.1 0.2 0.05]', ...
           'min', [0 0 -0.5]', 'max', [1 2 0.5]');
calls = {{0.4, 0.8, 0.1, [0.1 0.2 0.3]', [0.01 -0.02 0.03]'}, ...
         {0.4, 0.8, 0.1, q, [0.01 -0.02 0.03]', 'constant'}};
for t = [0 0.25 0.5 1.7 3 1]
  calls{end+1} = {0.4, 0.8, 0.1, [0.1 0.2 0.3]', [0.01 -0.02 0.03]', 'stochastic', p, t};
end
randn('reset');
record_sequences(outdir, 'oceanCurrents', 2, {calls});

rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
