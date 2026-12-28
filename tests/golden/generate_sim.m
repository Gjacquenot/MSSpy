% Reference data for the simulation scripts. Run by generate.m.
% The SIM*.m scripts return nothing, so their main loops are rebuilt as
% functions: the text before the post-processing, with a shorter run.
1;  % marks this file as a script, not a function

% `edits` holds pairs of regular expression and replacement
function upstream_loop(folder, file, name, outputs, cut, edits)
  text = strrep(fileread(file), sprintf('\r'), '');
  stop = regexp(text, cut, 'once', 'lineanchors');
  assert(~isempty(stop), '%s: no match for %s', name, cut);
  text = text(1:stop-1);
  header = sprintf('function [%s] = %s()', strjoin(outputs, ', '), name);
  if isempty(regexp(text, '^function', 'once', 'lineanchors'))
    text = [header sprintf('\n') text];  % a script, not a function
  end
  edits = [{'^function[^\n]*', header, '^ *(clearvars|close all);', ''}, edits];
  for i = 1:2:numel(edits)
    text = regexprep(text, edits{i}, edits{i+1}, 'lineanchors', 'dotexceptnewline');
  end
  locals = '';
  original = strrep(fileread(file), sprintf('\r'), '');
  % each local function runs to the next one, or to the end of the file
  starts = [regexp(original, '^function', 'start', 'lineanchors'), numel(original) + 1];
  for i = 1:numel(starts)-1
    helper = original(starts(i):starts(i+1)-1);
    signature = strtok(helper, sprintf('\n'));
    if ~isempty(regexp(signature, '(remus100WithWaves|depthReference|otterSimulationConfig|otterWithWaves|shiftPose)\(', 'once'))
      locals = [locals sprintf('\n') helper];
    end
  end
  fid = fopen(fullfile(folder, [name '.m']), 'w');
  fprintf(fid, '%s\nend\n%s\n', text, locals);
  fclose(fid);
end

% Run the loop and save every `step`-th row of its tables.
function record_sim(outdir, folder, craft, script, T_final, step, tables, edits, varargin)
  name = ['sim_' script(4:end)];
  if ~isempty(varargin), name = [name '_' varargin{1}]; end
  edits = [{'^T_final *= *[0-9]+;', sprintf('T_final = %g;', T_final), ...
            '^ *T_final *= *[0-9]+;', sprintf('T_final = %g;', T_final)}, edits];
  upstream_loop(folder, fullfile(craft, [script '.m']), name, tables, ...
                '^ *%+ *PLOTS', edits);
  rand('reset');
  randn('reset');
  out = cell(1, numel(tables));
  tic;
  [out{:}] = feval(name);
  printf('%s: %.1f s\n', name, toc);
  for i = 1:numel(out)
    out{i} = out{i}(1:step:end, :);
  end
  fid = fopen(fullfile(outdir, [name '.json']), 'w');
  fprintf(fid, '%s\n', jsonencode(struct('T_final', T_final, 'step', step, ...
                                         'out', {out})));
  fclose(fid);
end

addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
folder = tempname();
mkdir(folder);
addpath(folder);
auv = fullfile(mss, 'CRAFT', 'AUV');
ship = fullfile(mss, 'CRAFT', 'SHIP');
no_menu = {'^ *displayControlMethod[^\n]*', ''};

record_sim(outdir, folder, auv, 'SIMdsrv', 320, 100, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMclarke83', 30, 25, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMcontainer', 30, 10, {'simdata1', 'simdata2'}, no_menu);
record_sim(outdir, folder, ship, 'SIMfrigate', 120, 50, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMzeefakkel', 120, 50, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMnavalvessel', 30, 25, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMnorthernClipper', 40, 10, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMtanker', 650, 100, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMsemisub', 120, 20, {'simdata'}, no_menu);
for flag = 1:2
  edits = [{'ControlFlag *= *controlMethod\(methods\);', sprintf('ControlFlag = %d;', flag)}, no_menu];
  record_sim(outdir, folder, ship, 'SIMmariner', 130, 50, {'simdata'}, edits, sprintf('%d', flag));
end

ins = fullfile(mss, 'INS');
no_seed = {'^ *rng\(1\);[^\n]*', ''};
for flag = 1:2
  edits = [no_seed, {'^headingFlag *= *1;', sprintf('headingFlag = %d;', flag)}];
  record_sim(outdir, folder, ins, 'SIMquatMEKF', 1.5, 5, {'simdata'}, edits, sprintf('%d', flag));
  record_sim(outdir, folder, ins, 'SIMquatObserver', 1.5, 5, {'simdata'}, edits, sprintf('%d', flag));
end
record_sim(outdir, folder, ins, 'SIMaidedINSheave', 2, 50, {'simdata', 'posdata'}, ...
           {'^displayMethod[^\n]*', ''});

% the choices of the two menus
attitudes = {'compass', 'ahrs'};
aidings = {'position', 'position_velocity'};
for i = 1:2
  for j = 1:2
    choice = sprintf('attitudeMethod = ''%s''; aidingMethod = ''%s'';', attitudes{i}, aidings{j});
    record_sim(outdir, folder, ins, 'SIMaidedINSeuler', 1, 50, ...
               {'navEstimateData', 'attitudeData', 'arsBiasEstimateData', 'positionData'}, ...
               {'^\[attitudeMethod, aidingMethod\] = displayMethod[^\n]*', choice}, ...
               sprintf('%d%d', i, j));
  end
end
% attitudeFlag, velFlag, applicationFlag, pseudoFlag
choices = {[2 0 0 0], [1 1 1 0], [2 1 1 1], [1 0 0 0]};
for i = 1:numel(choices)
  choice = sprintf('attitudeFlag = %d; velFlag = %d; applicationFlag = %d; pseudoFlag = %d;', choices{i});
  record_sim(outdir, folder, ins, 'SIMaidedINSquat', 1, 50, {'simdata', 'posdata'}, ...
             {'^\[attitudeFlag,velFlag,applicationFlag,pseudoFlag\][^;]*;', choice}, ...
             sprintf('%d', i));
end

% the menus of the AUV scripts
edits = [no_menu, {'^ControlFlag *= *controlMethod\(\);', 'ControlFlag = 1;'}];
record_sim(outdir, folder, auv, 'SIMnpsauv', 30, 25, {'simdata', 'ALOSdata', 'currentData'}, edits, '1');
edits = [no_menu, {'^ControlFlag *= *controlMethod\(\);', 'ControlFlag = 2;'}];
record_sim(outdir, folder, auv, 'SIMnpsauv', 30, 25, {'simdata', 'ALOSdata', 'currentData'}, edits, '2');

% ControlFlag, KinematicsFlag, Hs
choices = {[4 2 1], [1 1 0], [2 2 0.5], [3 1 0]};
for i = 1:numel(choices)
  c = choices{i};
  menu = sprintf(['ControlFlag = %d; KinematicsFlag = %d; ' ...
      'environment = struct(''Hs'', %g, ''w0'', 1.5, ''beta_wave'', deg2rad(140)); ' ...
      'current = struct(''Vc'', hypot(0.5, 0.1), ''betaVc'', deg2rad(30), ' ...
      '''gammaVc'', atan2(0.1, 0.5), ''model'', ''stochastic'');'], c);
  edits = {'^\[ControlFlag, KinematicsFlag, environment, current\] = controlMethod\(\);', menu, ...
           '^ *savedRng = rng;', '', '^ *restoreRng = onCleanup[^\n]*', '', ...
           '^ *rng\(1, ''twister''\);', '', '^ *clear restoreRng', ''};
  tables = {'simData', 'alosData', 'currentData'};
  if c(3) > 0, tables{end+1} = 'waveData'; end
  % short runs: Octave is slow here
  durations = [20 20 20 30];
  record_sim(outdir, folder, auv, 'SIMremus100', durations(i), 50, tables, edits, sprintf('%d', i));
end

for flag = 1:2
  menu = sprintf(['ControlFlag = %d; Hs = 0.3; w0_spectrum = 2.7; ' ...
      'beta_wave = deg2rad(140); Vc = 0.3; betaVc = deg2rad(20); vD_c = 0.1;'], flag);
  edits = [{'^\[ControlFlag, Hs, w0_spectrum[^;]*= *controlMethod\(\);', menu}, no_seed];
  record_sim(outdir, folder, auv, 'SIMlauvMarie', 20, 10, {'simdata', 'ALOSdata', 'currentData'}, ...
             edits, sprintf('%d', flag));
end

rov = fullfile(mss, 'CRAFT', 'ROV');
record_sim(outdir, folder, rov, 'SIMblueROV2', 25, 10, {'simdata'}, no_seed);
record_sim(outdir, folder, rov, 'SIMblueROV2Heavy', 25, 10, {'simdata'}, no_seed);

% ALLOC is 0 in Octave. The time of the second switch is past the run.
record_sim(outdir, folder, ship, 'SIMosv', 60, 25, {'simdata', 'eta_WF', 'nu_WF'}, ...
           {'^ *h_waitbar = [^\n]*', '', '^ *waitbar\([^\n]*\n[^\n]*', '', '^ *close\(h_waitbar\);[^\n]*', ''});

usv = fullfile(mss, 'CRAFT', 'USV');
% the setup window: ControlFlag, useLegacy, waves, run length
choices = {[1 0 0 20], [2 1 0 20], [3 0 1 20], [4 0 1 20]};
for i = 1:numel(choices)
  c = choices{i};
  setup = sprintf(['cfg = otterSimulationConfig(); cfg.controlFlag = %d; ' ...
      'cfg.useLegacy = %d; cfg.environment.wavesEnabled = %d; ' ...
      'cfg.simulation.T_final = %d;'], c);
  record_sim(outdir, folder, usv, 'SIMotter', c(4), 10, {'simdata'}, ...
             [{'^cfg = guiSIMotter\(\);', setup, '^if isempty\(cfg\)\s*\n\s*return\s*\n\s*end', ''}, ...
              no_menu, no_seed], sprintf('%d', i));
end
% SIMsurveyUSV sets its duration in the time vector
record_sim(outdir, folder, usv, 'SIMsurveyUSV', 10, 25, {'simdata_off', 'simdata_on'}, ...
           {'^t = \(0:h:120\)'';', 't = (0:h:10)'';', '^saved_rng = rng;', '', ...
            '^restore_rng = onCleanup[^\n]*', '', '^clear restore_rng', '', no_seed{:}});

% the UAV script already returns its data
function varargout = skywalker_case(T_final)
  data = SIMskywalkerX8(T_final, false);
  varargout = {data.state, data.input, data.euler, data.course, ...
      data.courseReference, data.crossTrackError, data.airspeed, data.alpha, ...
      data.beta, data.courseCommand, data.time, data.trim.state, data.trim.input};
end
record(outdir, 'skywalker_case', 13, {{3.005}});

% the presets of hydroVesselConfig
record(outdir, 'hydroVesselConfig', 1, ...
       {{'supply.mat'}, {'s175.mat'}, {'tanker.mat'}, {'semisub.mat'}, ...
        {'fpso.mat'}, {'testShip.mat'}, {'LAUV_marie.mat'}, ...
        {'blueROV2.mat', true}, {'supply.mat', true}});

% SIMhydroVessel: the GUI is replaced by its default configuration
function out = hydrovessel_loop(folder, file)
  text = strrep(fileread(file), sprintf('\r'), '');
  start = regexp(text, '^function \[t, simdata, environment, vessel\] = simulateVessel', ...
                 'once', 'lineanchors');
  fid = fopen(fullfile(folder, 'simulateVessel.m'), 'w');
  fprintf(fid, '%s\n', regexprep(text(start:end), '^rng\(1\);[^\n]*', '', ...
                                 'lineanchors', 'dotexceptnewline'));
  fclose(fid);
  out = [];
end
hydrovessel_loop(folder, fullfile(mss, 'CRAFT', 'SIMhydroVessel.m'));

function [t, simdata] = hydrovessel_case(matFile, T_final, step)
  cfg = hydroVesselConfig(matFile);
  cfg.simulation.T_final = T_final;
  cfg.control.setpointChangeTime = T_final / 2;
  data = load(resolveHydroVesselFile(matFile), 'vessel');
  vessel = data.vessel;
  vessel.matFile = matFile;
  vessel.kappa_4 = cfg.damping.nonlinear_456(1);
  vessel.kappa_5 = cfg.damping.nonlinear_456(2);
  vessel.kappa_6 = cfg.damping.nonlinear_456(3);
  rand('reset');
  [t, simdata] = simulateVessel(vessel, cfg);
  t = t(1:step:end)';
  simdata = simdata(1:step:end, :);
end
record(outdir, 'hydrovessel_case', 2, ...
       {{'supply.mat', 10, 10}, {'tanker.mat', 10, 10}, {'semisub.mat', 10, 10}, ...
        {'LAUV_marie.mat', 4, 10}, {'s175.mat', 5, 10}});

rmpath(folder);
rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
