% Reference data for GNC. Run by generate.m.
1;  % marks this file as a script, not a function

% Call a function with persistent state through each sequence of argument lists.
function record_sequences(outdir, name, nout, sequences)
  cases = cell(1, numel(sequences));
  for i = 1:numel(sequences)
    clear('-f', name);   % reset the persistent variables
    steps = cell(1, numel(sequences{i}));
    for j = 1:numel(steps)
      out = cell(1, nout);
      [out{:}] = feval(name, sequences{i}{j}{:});
      steps{j} = struct();
      steps{j}.args = sequences{i}{j};
      steps{j}.out = out;
    end
    cases{i} = steps;
  end
  fid = fopen(fullfile(outdir, [name '.json']), 'w');
  fprintf(fid, '%s\n', jsonencode(cases));
  fclose(fid);
end

function [a, b] = hybridPath_coefficients(WP, r, lambda)
  path = hybridPath(WP, r, lambda, 0);
  a = path.coeff.a;
  b = path.coeff.b;
end
function signals = hybridPath_signals(WP, r, lambda, s)
  signals = getPathSignals(hybridPath(WP, r, lambda, 0), s);
end

record(outdir, 'sat', 1, {{[-3 0.5 3], 2}, {[-3 3]', [1 2]'}});
record(outdir, 'satlim', 1, {{[-3 0.5 3], -1, 2}});
record(outdir, 'allocPseudoinverse', 1, ...
       {{diag([2 3 4]), [1 1 0; 0 0 1; -1 1 5], diag([1 2 3]), [10 -5 2]'}, ...
        {diag([2 3 4 5]), [1 1 0 0; 0 0 1 1; -1 1 5 -5], eye(4), [10 -5 2]'}});
record(outdir, 'refModel', 3, {{0, 0, 0, 1, 2, 1, 0.5, 0.1, 0}, {3, 0.5, 0.2, -3, 2, 1, 0.5, 0.1, 1}, ...
                               {0, 0.99, 2, 10, 1, 1, 0.5, 0.1, 0}});
t = [-1 0 2.5 5 10 12];
record(outdir, 'refModelPolyExp', 1, {{t, 10, 1, 5, 'exponential'}, {t, 10, 1, 5, 'exponential', 4}, ...
                                      {t, 10, 1, 5, 'cubic'}, {t, 10, 1, 5, 'quintic'}});
record(outdir, 'LOSobserver', 2, {{0.1, 0, 0.5, 0.1, 1}, {3.1, 0.2, -3.1, 0.05, 2}});
record(outdir, 'crosstrack', 3, {{100, 50, 0, 0, 40, 40}, {-5, 20, 3, -4, 1, 2}});
record(outdir, 'crosstrackWpt', 1, {{100, 50, 0, 0, 40, 40}, {-5, 20, 3, -4, 1, 2}});
record(outdir, 'crosstrackWpt3D', 1, {{[100 50 20]', [0 0 0]', [40 40 5]'}});

wpt = struct();
wpt.pos = struct('x', [0 50 100 100]', 'y', [0 0 40 120]', 'z', [0 5 5 10]');
record(outdir, 'addIntermediateWaypoints', 1, {{wpt, 4}, {wpt, 1}});

% Guidance laws: a track near the waypoints that passes all of them.
track = [0 2 0; 20 6 1; 45 3 4; 60 2 5; 85 25 6; 99 38 5; 104 60 7; 96 100 9; 101 119 10; 103 140 10];
chi = cell(1, rows(track)); ilos = chi; alos = chi; alos3d = chi;
for i = 1:rows(track)
  x = track(i, 1); y = track(i, 2); z = track(i, 3);
  chi{i} = {x, y, 20, 10, wpt};
  ilos{i} = {x, y, 20, 0.5, 0.5, 10, wpt};
  alos{i} = {x, y, 20, 0.02, 0.5, 10, wpt};
  alos3d{i} = {x, y, z, 20, 15, 0.02, 0.03, 0.001, 0.5, 10, wpt};
end
record_sequences(outdir, 'LOSchi', 2, {chi});
record_sequences(outdir, 'ILOSpsi', 2, {ilos});
record_sequences(outdir, 'ALOSpsi', 4, {alos});
record_sequences(outdir, 'ALOS3D', 6, {alos3d});

% Paths
record(outdir, 'hermiteSpline', 10, {{wpt, 4, 1}});
% order3 and order5 take a drawmode argument that the port does not have.
function [table, len] = order3_nodraw(x, y, varargin)
  [table, len] = order3(x, y, 0, varargin{:});
end
function [table, len] = order5_nodraw(constraint, x, y)
  [table, len] = order5(0, constraint, x, y);
end
record(outdir, 'order3_nodraw', 2, {{[0 10 30 40], [0 5 -5 10], 1, 1, 0, 0, 1}, ...
                                    {[0 10 30], [0 5 -5], 2, 0, 0, 0, 0}, ...
                                    {[0 10], [0 5], 1, 1, 1, 0, 0}});
record(outdir, 'order5_nodraw', 2, {{0, [0 10 30 40], [0 5 -5 10]}, {1, [0 1 30 31], [0 20 21 0]}, ...
                                    {1, [0 10], [0 5]}});

WP = [0 0; 10 5; 30 -5; 40 10];
record(outdir, 'hybridPath_coefficients', 2, {{WP, 1, 0.5}, {WP, 2, 0.3}});
record(outdir, 'hybridPath_signals', 1, {{WP, 1, 0.5, -1}, {WP, 1, 0.5, 0.4}, ...
                                         {WP, 2, 0.3, 1.7}, {WP, 2, 0.3, 9}});

[w, px, py, dx, dy, pi_h, pp_x, pp_y] = hermiteSpline(wpt, 8, 1);
record(outdir, 'projectToPath', 1, {{w, px, py, 3, 2, pi_h, 1, 5}, {w, px, py, 60, 10, pi_h, 7, 4}, ...
                                    {w, px, py, 101, 125, pi_h, 100, 3}, {w, px, py, 0, -5, pi_h, 3, 0}});

adaptive = {}; plain = {};
idx = 1; idx_plain = 1;
clear('-f', 'ALOSpsiHermite');
points = [1 2; 20 6; 45 3; 60 2; 85 25; 99 38];
for i = 1:rows(points)
  a = {w, px, py, dx, dy, pi_h, points(i,1), points(i,2), 1, 20, pp_x, pp_y, idx, 8, 0.02};
  [~, idx] = ALOSpsiHermite(a{:});
  adaptive{end+1} = a;
  b = {w, px, py, dx, dy, pi_h, points(i,1), points(i,2), 1, 20, pp_x, pp_y, idx_plain, 8};
  idx_plain = idx;
  plain{end+1} = b;
end
record_sequences(outdir, 'ALOSpsiHermite', 3, {adaptive, plain});

% Controllers
heading = {}; limited = {}; smc = {}; smc_limited = {}; pid3 = {}; pid6 = {};
M3 = diag([100 200 50]); M6 = diag([100 200 300 10 20 50]);
for i = 1:8
  psi = 3.0 + 0.05 * i; r = 0.01 * i;
  heading{i} = {psi, r, -3.0, 0.2, 50, 1.0, 1.0, 0.5};
  limited{i} = {psi, r, -3.0, 0.02, 50, 1.0, 1.0, 0.5, 0.4, 5};
  smc{i} = {psi, r, -3.1, 0.01, 0.0, 1, 0.1, 0.5, 0.05, 0.5, 10, 0.5};
  smc_limited{i} = {psi, r, -3.1, 0.01, 0.0, 1, 0.1, 0.5, 5, 0.5, 10, 0.5, 0.3};
  eta = [i 0.5*i 3.0]'; nu = [0.2 0.1 0.05]';
  pid3{i} = {eta, nu, [5 5 -3]', M3, diag([1 1 1.5]), diag([1 1 1]), 10, 0.1};
  pid6{i} = {[eta(1:2); 0; 0; 0; eta(3)], [nu(1:2); 0; 0; 0; nu(3)], [5 5 -3]', M6, ...
             diag([1 1 1.5]), diag([1 1 1]), 10, 0.1};
end
record_sequences(outdir, 'headingAutopilot', 1, {heading, limited});
record_sequences(outdir, 'integralSMCheading', 1, {smc, smc_limited});
record_sequences(outdir, 'PIDnonlinearMIMO', 1, {pid3, pid6});

% Navigation
Qd = diag([0.01 0.001]); Rd = diag([1 1]);
ned = {}; ll = {}; given = {};
for i = 1:7
  ned{i} = {2*i, i + 0.3*(-1)^i, 0.1, 3, 'NED', Qd, Rd};
  ll{i} = {1.1 + 1e-6*i, 0.18 + 2e-6*i, 0.1, 2, 'LL', Qd, 1e-10 * Rd, 0.02, 0.2};
  given{i} = {2*i, i, 0.1, 1, 'NED', Qd, Rd, 0.02, 0.2, [1 1 2 0.5 0]'};
end
record_sequences(outdir, 'EKF_5states', 1, {ned, ll, given});
