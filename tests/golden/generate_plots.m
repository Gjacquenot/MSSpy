% Reference data for the figures of the SIM*.m scripts. Run by generate.m.
1;  % marks this file as a script, not a function

% Deterministic values with a different offset in every column, so that a plot
% of the wrong column shows. tests/test_plotting.py builds the same numbers.
function out = syn(N, K, seed)
  out = sin((1:N)' * 0.7 + (1:K) * 1.3 + seed) * 0.5 + (1:K) * 0.01;
end

function out = unit_rows(q)
  out = q ./ sqrt(sum(q .^ 2, 2));
end

function text = local_function(source, name)
  starts = [regexp(source, '^function', 'start', 'lineanchors'), numel(source) + 1];
  for i = 1:numel(starts)-1
    text = source(starts(i):starts(i+1)-1);
    if ~isempty(regexp(strtok(text, "\n"), [name ' *\('], 'once')), return; end
  end
  error('No function %s', name);
end

% The plotting part of a script: from the PLOTS title to the vehicle data.
function text = plot_section(source)
  start = regexp(source, '^ *%+ *PLOTS', 'once', 'lineanchors');
  text = source(start:end);
  stop = regexp(text, '^ *function ', 'once', 'lineanchors');
  if ~isempty(stop), text = text(1:stop-1); end
  stop = regexp(text, '^ *(vehicleData|vesselData) *=', 'once', 'lineanchors');
  if ~isempty(stop)
    text = text(1:stop-1);
  else  % drop the end of the enclosing function
    text = regexprep(text, '^end\>[^\n]*((\n[ \t]*(%[^\n]*)?)*)\s*\z', '$1', ...
                     'lineanchors');
  end
end

% Run `body` with the variables of `v` and return the recorded lines.
function out = draw(folder, name, v, body, helpers)
  global rec
  rec = struct('figure', 0, 'last', 0, 'cell', [0 0 1 1], 'lines', {{}}, ...
               'held', {{}}, 'reversed', {{}});
  unpack = '';
  fields = fieldnames(v);
  for i = 1:numel(fields)
    unpack = [unpack sprintf('%s = v.%s;\n', fields{i}, fields{i})];
  end
  fid = fopen(fullfile(folder, [name '.m']), 'w');
  fprintf(fid, 'function %s(v)\n%s%s\nend\n%s\n', name, unpack, body, helpers);
  fclose(fid);
  rehash();
  feval(name, v);
  lines = cellfun(@(l) rmfield(l, 'key'), rec.lines, 'UniformOutput', false);
  out = struct('lines', {lines}, 'reversed', {rec.reversed});
end

folder = tempname();
mkdir(folder);
addpath(folder);
global rec
records = struct();
stubs = fullfile(fileparts(mfilename('fullpath')), 'stubs', 'figures');

N = 7;
t = (0:N-1)' * 0.5;
M = 4;
wpt = struct('pos', struct('x', [0 10 25], 'y', [0 5 -5], 'z', [0 3 8]));
craft = fullfile(mss, 'CRAFT');
read = @(varargin) strrep(fileread(fullfile(varargin{:}, '')), "\r", '');

cases = {};  % name, script, variables, names of local functions

ship = fullfile(craft, 'SHIP');
long_t = (0:449)' * 0.5;  % animateShip thins long paths
cases(end+1, :) = {'clarke83', fullfile(ship, 'SIMclarke83.m'), ...
                   struct('t', long_t, 'simdata', syn(450, 6, 1)), {}};
cases(end+1, :) = {'container', fullfile(ship, 'SIMcontainer.m'), ...
    struct('t', t, 'simdata1', syn(N, 10, 1), 'simdata2', syn(N, 9, 2)), {}};
for name = {'frigate', 'zeefakkel'}
  cases(end+1, :) = {name{1}, fullfile(ship, ['SIM' name{1} '.m']), ...
                     struct('t', t, 'simdata', syn(N, 6, 1)), {}};
end
for flag = 1:2
  cases(end+1, :) = {sprintf('mariner_%d', flag), fullfile(ship, 'SIMmariner.m'), ...
      struct('t', t, 'simdata', syn(N, 15, 1), 'U0', 7.7175, 'ControlFlag', flag, ...
             'wayPoints', [wpt.pos.x' wpt.pos.y'], 'R_switch', 4), ...
      {'plotStraightLinesAndCircles'}};
end
cases(end+1, :) = {'navalvessel', fullfile(ship, 'SIMnavalvessel.m'), ...
                   struct('t', t, 'simdata', syn(N, 11, 1)), {}};
cases(end+1, :) = {'northernClipper', fullfile(ship, 'SIMnorthernClipper.m'), ...
    struct('t', t, 'simdata', syn(N, 18, 1), 'psi_ref', 0.9, ...
           'n_max', [250 250 250 250 160 160]'), {}};
cases(end+1, :) = {'tanker', fullfile(ship, 'SIMtanker.m'), ...
                   struct('t', t, 'simdata', syn(N, 12, 1)), {}};
cases(end+1, :) = {'semisub', fullfile(ship, 'SIMsemisub.m'), ...
    struct('t', t, 'simdata', syn(N, 12, 1), 'psi_d', 0.17), {}};
osv = struct('t', t, 'simdata', syn(N, 18, 1), 'show_WF', true, ...
             'n_max', [140 141 200 201]', 'az_max', pi / 3);
osv.eta = osv.simdata(:, 1:6);
osv.nu = osv.simdata(:, 7:12);
osv.eta_total = osv.eta + syn(N, 6, 2);
osv.nu_total = osv.nu + syn(N, 6, 3);
cases(end+1, :) = {'osv', fullfile(ship, 'SIMosv.m'), osv, {'plotMotion'}};

auv = fullfile(craft, 'AUV');
cases(end+1, :) = {'dsrv', fullfile(auv, 'SIMdsrv.m'), ...
                   struct('t', t, 'simdata', syn(N, 8, 1)), {}};
for flag = 1:2
  cases(end+1, :) = {sprintf('npsauv_%d', flag), fullfile(auv, 'SIMnpsauv.m'), ...
      struct('t', t, 'simdata', syn(N, 29, 1), 'ALOSdata', syn(N, 4, 2), ...
             'currentData', syn(N, 3, 3), 'wpt', wpt, 'ControlFlag', flag), {}};
end
environment = struct('Hs', 1.2, 'w0', 1.5);
% ControlFlag, KinematicsFlag, waves
choices = [4 2 1; 1 1 0; 3 2 0];
for i = 1:3
  c = choices(i, :);
  x = syn(N, 13 - (c(2) == 1), 4);
  if c(2) == 2, x(:, 10:13) = unit_rows(x(:, 10:13)); end
  v = struct('t', t, 'simData', [syn(N, 10, 1) x], 'alosData', syn(N, 4, 2), ...
             'currentData', syn(N, 3, 3), 'wpt', wpt, 'nTimeSteps', N, ...
             'ControlFlag', c(1), 'KinematicsFlag', c(2), ...
             'environment', environment, 'waveModel', []);
  if c(3)
    v.waveModel = 1;
    v.waveData = syn(N, 13, 5);
  end
  cases(end+1, :) = {sprintf('remus100_%d', i), fullfile(auv, 'SIMremus100.m'), v, {}};
end
spectrum = struct('Hs', 1.2, 'w0', 1.5, 'beta_wave', 2.4, 'spectrumType', 'JONSWAP', ...
                  'spreadingFlag', true, 'Omega', linspace(0.5, 3, N)', ...
                  'mu', linspace(-pi / 2, pi / 2, 8), 'S_M', syn(N, 8, 6));
% ControlFlag, spreading
choices = [1 0; 2 1];
for i = 1:2
  e = spectrum;
  e.spreadingFlag = logical(choices(i, 2));
  cases(end+1, :) = {sprintf('lauvMarie_%d', i), fullfile(auv, 'SIMlauvMarie.m'), ...
      struct('t', t, 'simdata', syn(N, 38, 1), 'ALOSdata', syn(N, 4, 2), ...
             'currentData', syn(N, 3, 3), 'wpt', wpt, ...
             'ControlFlag', choices(i, 1), 'environment', e), {}};
end

rov = fullfile(craft, 'ROV');
for name = {'blueROV2', 'blueROV2Heavy'}
  n = 6 + 2 * strcmp(name{1}, 'blueROV2Heavy');
  cases(end+1, :) = {name{1}, fullfile(rov, ['SIM' name{1} '.m']), ...
      struct('t', t, 'simdata', syn(N, 34 + 2 * n, 1), 'wpt', wpt, 'nThrusters', n), ...
      {'plotComponents'}};
end

usv = fullfile(craft, 'USV');
% ControlFlag, waves, spreading
choices = [1 1 1; 2 1 0; 3 0 0; 4 0 0];
for i = 1:4
  c = choices(i, :);
  e = spectrum;
  e.spreadingFlag = logical(c(3));
  v = struct('t', t, 'simdata', syn(N, 27, 1), 'ControlFlag', c(1), 'wpt', wpt, ...
             'R_switch', 4, 'x_path', syn(9, 1, 2), 'y_path', syn(9, 1, 3), ...
             'environment', e, 'waveModel', []);
  if c(2), v.waveModel = 1; end
  cases(end+1, :) = {sprintf('otter_%d', i), fullfile(usv, 'SIMotter.m'), v, ...
                     {'plotStraightLinesAndCircles', 'plotHermiteSplines'}};
end
cases(end+1, :) = {'surveyUSV', fullfile(usv, 'SIMsurveyUSV.m'), ...
    struct('t', t, 'simdata_off', syn(N, 29, 1), 'simdata_on', syn(N, 29, 2), ...
           'gyro', struct('tau_max', 300)), {}};

ins = fullfile(mss, 'INS');
posdata = [syn(M, 1, 7) syn(M, 3, 8)];
cases(end+1, :) = {'aidedINSheave', fullfile(ins, 'SIMaidedINSheave.m'), ...
    struct('t', t, 'simdata', syn(N, 6, 1), 'posdata', posdata(:, 1:2), ...
           'f_s', 1000, 'f_pos', 10), {}};
for i = 1:2
  methods = {'compass', 'ahrs'};
  cases(end+1, :) = {['aidedINSeuler_' methods{i}], fullfile(ins, 'SIMaidedINSeuler.m'), ...
      struct('t', t, 'trueData', syn(N, 15, 1), 'navEstimateData', syn(N, 9, 2), ...
             'attitudeData', syn(N, 3, 3), 'arsBiasEstimateData', syn(N, 3, 4), ...
             'positionData', posdata, 'attitudeMethod', methods{i}, ...
             'f_fast', 1000, 'f_slow', 5), {}};
end
x_hat = syn(N, 16, 2);
x_hat(:, 10:13) = unit_rows(x_hat(:, 10:13));
cases(end+1, :) = {'aidedINSquat', fullfile(ins, 'SIMaidedINSquat.m'), ...
    struct('t', t, 'simdata', [syn(N, 15, 1) x_hat], 'posdata', posdata, ...
           'f_fast', 1000, 'f_slow', 5), {}};
quat = [syn(N, 6, 1) unit_rows(syn(N, 4, 2)) syn(N, 3, 3)];
for name = {'quatMEKF', 'quatObserver'}
  cases(end+1, :) = {name{1}, fullfile(ins, ['SIM' name{1} '.m']), ...
      struct('simdata', quat, 'h_slow', 0.5, 'T_final', (N - 1) * 0.5, 'N_slow', N), {}};
end

addpath(stubs, '-begin');
for i = 1:size(cases, 1)
  source = read(cases{i, 2});
  helpers = cellfun(@(f) local_function(source, f), cases{i, 4}, ...
                    'UniformOutput', false);
  records.(cases{i, 1}) = draw(folder, ['plotcase_' cases{i, 1}], cases{i, 3}, ...
                               plot_section(source), strjoin(helpers, "\n"));
end

% The scripts whose plots are functions
source = read(craft, 'UAV', 'SIMskywalkerX8.m');
data = struct('time', t, 'state', syn(N, 14, 1), 'course', syn(N, 1, 2), ...
    'courseReference', syn(N, 1, 3), 'courseCommand', syn(N, 1, 4), ...
    'euler', syn(N, 3, 5), 'crossTrackError', syn(N, 1, 6), ...
    'airspeed', syn(N, 1, 7), 'altitudeReference', 100, 'airspeedReference', 18, ...
    'waypointsNE', [wpt.pos.x' wpt.pos.y']);
records.skywalkerX8 = draw(folder, 'plotcase_skywalkerX8', struct('data', data), ...
    'plotFlight(data)', local_function(source, 'plotFlight'));

source = read(craft, 'SNAKE', 'SIMeelume.m');
kc = eelume();
state = syn(N, 29, 1);
state(:, kc.index.quaternion) = unit_rows(state(:, kc.index.quaternion));
data = struct('time', t, 'state', state, 'positionReference', syn(N, 3, 2), ...
    'quaternionReference', unit_rows(syn(N, 4, 3)), 'jointReference', syn(N, 8, 4));
records.eelume = draw(folder, 'plotcase_eelume', struct('data', data, 'kc', kc), ...
    'plotResults(data, kc)', local_function(source, 'plotResults'));

records.hydroVessel = draw(folder, 'plotcase_hydroVessel', ...
    struct('t', t, 'simdata', syn(N, 31, 1), 'environment', spectrum), ...
    'plotSIMhydroVessel(t, simdata, environment);', '');

rmpath(stubs, folder);
fid = fopen(fullfile(outdir, 'plot_case.json'), 'w');
fprintf(fid, '%s\n', jsonencode(records));
fclose(fid);
