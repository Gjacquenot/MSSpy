% Reference data for the CRAFT models. Run by generate.m.
1;  % marks this file as a script, not a function

% A repeatable state vector with no zeros, so that every term contributes
function x = wavy(n, scale, shift)
  x = scale .* sin((1:n)' * 1.7 + shift);
end

calls = {};
for k = 1:3
  calls{end+1} = {wavy(5, 0.3, k), 0.4 * sin(2 * k)};
end
calls{end+1} = {wavy(5, 0.3, 1), 1.5};     % saturated
record(outdir, 'DSRV', 2, calls);

% remus100: Euler angles and quaternion, forward and reverse propeller
q = [0.9 0.1 -0.2 0.3]'; q = q / norm(q);
x13 = [wavy(9, 0.4, 2); q];
x13(1) = 1.5;
record(outdir, 'remus100', 3, ...
       {{wavy(12, 0.4, 1), [0.1 -0.2 900]', 0.3, 0.8, 0.1}, ...
        {x13, [0.6 -0.6 -2000]', 0.3, 0.8}, ...
        {[1.5; wavy(11, 0.2, 3)], [0.05 0.02 1200]'}});

record(outdir, 'npsauv', 4, ...
       {{[1.8; wavy(11, 0.3, 1); 0.1; -0.2; 0.15; 0.05; 900], [0.2 -0.1 0.1 -0.1 1100]', 0.3, 0.8, 0.1}, ...
        {[1.2; wavy(11, 0.2, 4); 0.5; -0.5; 0.4; -0.4; -2000], [0 0 0 0 0]'}, ...
        {[-0.8; wavy(11, 0.2, 2); 0; 0; 0; 0; 700], [0.1 0.1 0 0 500]', 0.2, 1.5}});

record(outdir, 'mariner', 2, ...
       {{[0.5; 0.3; 0.01; 10; 20; 0.3; 0.1], 0.2}, ...
        {[-0.4; -0.3; -0.02; 1; 2; -2; -0.8], -1.2, 6}, ...
        {[0; 0; 0; 0; 0; 0; 0], 0.01}});

record(outdir, 'container', 2, ...
       {{[7; 0.3; 0.01; 10; 20; 0.3; 0.02; 0.1; 0.05; 80], [0.1 90]'}, ...
        {[5; -0.5; -0.02; 1; 2; -1; -0.01; -0.2; -0.3; 15], [-0.5 200]'}});

record(outdir, 'Lcontainer', 2, ...
       {{wavy(9, 0.2, 1), 0.1}, {wavy(9, 0.1, 2), -0.5, 9}});

record(outdir, 'tanker', 2, ...
       {{[8; 0.4; 0.01; 10; 20; 0.3; 0.05; 70], [0.1 80 200]'}, ...
        {[6; -0.5; -0.02; 1; 2; -1; -0.3; 40], [-0.5 200 25]'}});

record(outdir, 'clarke83', 2, ...
       {{5, 100, 20, 8, 0.7, 27, -2}, {0, 50, 10, 3, 0.6, 12, 1, 40}});

record(outdir, 'frigate', 3, ...
       {{0.02, 5.5, 0.1, 0.3}, {-0.01, 10, -0.2, -1, 0.001}, {0.03, 12, 0, 0.05}});
record(outdir, 'zeefakkel', 3, ...
       {{0.02, 1.5, 0.1, 0.3}, {-0.01, 4.5, -0.2, -1, 0.001}, {0.03, 7, 0, 0.05}});

record(outdir, 'northernClipper', 4, ...
       {{wavy(6, 1.5, 1), [1e5 -2e4 5e5]'}, {wavy(6, 0.5, 2), [0 0 0]'}});

record(outdir, 'navalvessel', 2, ...
       {{[6; 0.4; 0.05; 0.03; 0.1; 0.7], [1e4 -2e3 5e3 1e5]'}, ...
        {[-2; -0.6; -0.04; -0.02; -0.2; -2], [0 0 0 0]'}});

record(outdir, 'otter_legacy', 6, ...
       {{[1; wavy(11, 0.2, 1)], [60 80]', 25, [0.05 0 -0.35]', 0.3, 0.8}, ...
        {wavy(12, 0.3, 2), [-200 200]', 10, [-0.1 0.1 -0.2]', 0, 0}});

vessel = struct();
vessel.M = diag([60 80 90 10 20 30]) + 0.5 * (ones(6) - eye(6));
vessel.Minv = inv(vessel.M);
vessel.D = diag([10 20 30 4 5 6]) + 0.1 * (ones(6) - eye(6));
vessel.G = diag([0 0 2000 300 400 0]);
vessel.powerBased.nonlinear_456 = [5 1 3];
gyro = struct('enabled', true, 'K_g', 40, 'k', 80, 'lambda', 2, 'B_g', 0.5, ...
              'D_g', 0.2, 'G_g', 3, 'I_g', 0.8, 'K_v', 5, 'tau_max', 20, ...
              'delta', 0.05, 'K_coulomb', 0.4);
off = gyro;
off.enabled = false;
x = [wavy(12, 0.3, 1); 0.2; 0.5];
stuck = [wavy(12, 0.3, 2); -0.3; 0.01];
tau = wavy(6, 10, 1);
record(outdir, 'surveyUSV', 3, ...
       {{x, tau, vessel, gyro}, {stuck, tau, vessel, gyro}, {x, tau, vessel, off}});

xa = [18; 0.5; 1.2; 0.1; -0.05; 0.08; 1; 2; -100; q; 600];
record(outdir, 'skywalkerX8', 2, ...
       {{xa, [0.05 -0.1 0.6]'}, ...
        {xa, [-0.1 0.1 1.4]', [3 -2 0.5]'}, ...
        {[12; -1; 0.5; wavy(10, 0.3, 3); -5], [0 0 -0.2]'}});

% rig draws figures and saves rig.mat in the current folder
function varargout = rig_quiet(varargin)
  here = pwd;
  cd(tempdir);
  [varargout{1:11}] = rig(varargin{:});
  cd(here);
  close all;
end
set(0, 'defaultfigurevisible', 'off');
record(outdir, 'rig_quiet', 11, {{}, {'CG'}});

record(outdir, 'gravity', 1, {{0}, {0.7}, {1.4}});
