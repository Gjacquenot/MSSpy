% Reference data for INS, vessel periods and maneuvering tests. Run by generate.m.
1;  % marks this file as a script, not a function

addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
set(0, 'defaultfigurevisible', 'off');

% several time steps of an attitude estimator, feeding the state back
function [history, P_prd] = mekf_run(quat, b_ars, P_prd, params, imus)
  history = zeros(numel(imus), 7);
  for i = 1:numel(imus)
    [quat, b_ars, P_prd] = quatMEKF(quat, b_ars, P_prd, params{:}, imus{i});
    history(i,:) = [quat' b_ars'];
  end
end
function history = observer_run(quat, b_ars, params, imus)
  history = zeros(numel(imus), 7);
  for i = 1:numel(imus)
    [quat, b_ars] = quatObserver(quat, b_ars, params{:}, imus{i});
    history(i,:) = [quat' b_ars'];
  end
end

m_ref = [13559; 921; 50209];
q0 = [0.9; 0.1; -0.2; 0.3]; q0 = q0 / norm(q0);
b0 = [0.01; -0.02; 0.005];
imu6 = [0.3 -0.2 -9.7 0.02 -0.01 0.03];
imu7 = [imu6 0.4];
imu9 = [imu6 13000 1500 50000];
imu9b = [-0.5 0.4 -9.9 -0.1 0.2 -0.05 12000 -900 51000];
Qd = diag([0.01 0.01 0.01 0.001 0.001 0.001]);
P0 = eye(6) * 0.1;
params = {0.02, Qd, eye(6) * 0.05, 300, m_ref};
record(outdir, 'mekf_run', 2, ...
       {{q0, b0, P0, params, {imu9, imu9b, imu9}}, ...
        {q0, b0, P0, params, {imu6, imu6}}, ...
        {q0, b0, P0, {0.02, Qd, diag([0.1 0.1 0.1 0.05]), 300, m_ref}, {imu7, imu7}}});
params = {0.02, 0.1, 1.5, 0.8, m_ref};
record(outdir, 'observer_run', 1, ...
       {{q0, b0, params, {imu9, imu9b, imu9}}, {q0, b0, params, {imu7, imu7}}, ...
        {q0, b0, params, {imu6, imu6}}});

F = [0.1 -0.2 -9.8; 1.5 2.0 -9.0; -3 0.5 -8; 0 0 -9.81];
M = [13559 921 50209; 12000 -3000 49000; 100 200 300; -5 6 7];
record(outdir, 'acc2rollpitch', 2, {{F}, {F, [0.1 -0.1 0.2]}, {F(2,:)'}});
record(outdir, 'staticRollPitchYaw', 3, {{F}, {F, M}, {F(3,:), M(3,:)}});
record(outdir, 'magneticField', 4, {{1}, {5}, {8}, {30}});

% aided INS filters; each case is one time step
x9 = [10; -5; 2; 1.5; 0.3; -0.1; 0.02; -0.01; 0.03];
P9 = eye(9) * 0.5 + 0.01 * ones(9);
Qd12 = diag([0.1 0.1 0.1 0.01 0.01 0.01 0.2 0.2 0.2 0.02 0.02 0.02]);
y_ahrs = [0.1; -0.05; 1.2];
f_imu = [0.4; -0.2; -9.6];
y_pos = [10.5; -4.8; 2.2];
y_vel = [1.4; 0.4; -0.05];
record(outdir, 'ins_ahrs', 2, ...
       {{x9, P9, 1.1, 0.05, diag([0.1 0.1 0.1 0.01 0.01 0.01]), [], 300, f_imu, y_ahrs}, ...
        {x9, P9, 1.1, 0.05, diag([0.1 0.1 0.1 0.01 0.01 0.01]), eye(3), 300, f_imu, y_ahrs, y_pos}, ...
        {x9, P9, 1.1, 0.05, diag([0.1 0.1 0.1 0.01 0.01 0.01]), eye(6), 300, f_imu, y_ahrs, y_pos, y_vel}});

x15 = [x9; 0.08; -0.04; 1.15; 0.001; -0.002; 0.003];
P15 = eye(15) * 0.3 + 0.005 * ones(15);
imu = [f_imu; 0.02; -0.03; 0.05];
record(outdir, 'ins_euler', 2, ...
       {{x15, P15, 1.1, 0.05, Qd12, [], 300, 500, imu, 1.2}, ...
        {x15, P15, 1.1, 0.05, Qd12, eye(7), 300, 500, imu, 1.2, y_pos}, ...
        {x15, P15, 1.1, 0.05, Qd12, eye(10), 300, 500, imu, -3.0, y_pos, y_vel}});

Rd = struct('applicationFlag', 1, 'pseudoFlag', 0, 'position', eye(3), ...
    'velocity', 0.5 * eye(3), 'magnetometer', 0.1 * eye(3), ...
    'gravityRefVector', 0.2 * eye(3), 'compass', 0.05, 'pseudoMeasSeaLevel', 0.3);
q_ins = q0;
b_ars = [0.001; -0.002; 0.003];
x16 = [x9; q_ins; b_ars];
x17 = [x16; 0.4];
P16 = eye(16) * 0.3 + 0.005 * ones(16);
Rd_off = Rd; Rd_off.applicationFlag = 0;
Rd_pseudo = Rd; Rd_pseudo.pseudoFlag = 1;
h = 0.05;
mekf = {};
mekf_psi = {};
for c = {{x16, P15, Rd}, {x16, P15, Rd_off}, {x17, P16, Rd_pseudo}}
  [x, P, R] = c{1}{:};
  Qd = Qd12;
  if R.pseudoFlag
    Qd = blkdiag(Qd12, 0.05);  % one more noise input for the depth integrator
  end
  base = {x, P, 1.1, h, Qd, R, 300, 500};
  mekf{end+1} = [base, {imu', m_ref}];
  mekf{end+1} = [base, {imu', m_ref, y_pos}];
  mekf{end+1} = [base, {[imu; 13000; 1500; 50000]', m_ref}];
  mekf{end+1} = [base, {[imu; 13000; 1500; 50000]', m_ref, y_pos, y_vel}];
  mekf_psi{end+1} = [base, {imu(1:3), imu(4:6), []}];
  mekf_psi{end+1} = [base, {imu(1:3), imu(4:6), 1.2}];
  mekf_psi{end+1} = [base, {imu(1:3), imu(4:6), 1.2, y_pos}];
  mekf_psi{end+1} = [base, {imu(1:3), imu(4:6), -3.0, y_pos, y_vel}];
end
record(outdir, 'ins_mekf', 2, mekf);
record(outdir, 'ins_mekf_psi', 2, mekf_psi);

p_0 = 101325;
record_sequences(outdir, 'ins_heave', 2, ...
    {{{[1; 0.1; 0.02], eye(3), 0.1, diag([0.1 0.01]), 0.5, 100, 1.1, 1025, f_imu, 0.1, -0.05, p_0, p_0 + 9000}, ...
      {[1.1; 0.2; 0.01], eye(3) * 0.5, 0.1, diag([0.1 0.01]), 0.5, 100, 1.1, 1025, f_imu, 0.1, -0.05, p_0, p_0 + 11000}, ...
      {[1.2; 0.1; 0.01], eye(3) * 0.4, 0.1, diag([0.1 0.01]), 0.5, 100, 1.1, 1025, f_imu', 0.2, 0.1}}});

% simulated IMU signals, with the deterministic randn stub
function [history, f, w, m] = signal_run(signalNo, n)
  randn('reset');
  x = [1; 2; 3; 0.1; 0.2; 0.3; 0.01; 0; -0.01; 0.1; -0.2; 0.3; 0; 0.001; 0];
  history = zeros(n, 15); f = zeros(n, 3); w = zeros(n, 3); m = zeros(n, 3);
  for i = 1:n
    [x, f_imu, w_imu, m_imu] = insSignal(x, 0.1, (i-1) * 0.1, 1.1, [13559; 921; 50209], signalNo);
    history(i,:) = x'; f(i,:) = f_imu'; w(i,:) = w_imu'; m(i,:) = m_imu';
  end
end
record(outdir, 'signal_run', 4, {{1, 4}, {2, 4}});

% natural periods, with the data of the vessel files
function [T, zeta, omega_d, omega_n] = periods_case(file, method, skew)
  data = load(resolveHydroVesselFile(file), 'vessel');
  v = data.vessel;
  if size(v.A, 4) > 1
    A = v.A(:,:,:,1); B = v.B(:,:,:,1);
  else
    A = v.A; B = v.B;
  end
  C = v.C(:,:,1,1);
  if nargin == 3  % non-symmetric added mass takes another eigenvalue solver
    A(3,5,:) = A(3,5,:) + skew;
    A(4,3,:) = A(4,3,:) - skew;
  end
  [T, zeta, omega_d, omega_n] = vesselPeriods(v.freqs, v.MRB, A, B, C, method, false);
end
record(outdir, 'periods_case', 4, ...
       {{'supply.mat', 'decoupled'}, {'supply.mat', 'coupled'}, ...
        {'otter_80kg.mat', 'decoupled'}, {'otter_80kg.mat', 'coupled'}, ...
        {'otter_80kg.mat', 'coupled', 2}, {'supply.mat', 'coupled', 5e5}});

record(outdir, 'lqtracker', 2, ...
       {{[0 1; -2 -3], [0; 1], [1 0], 10, 1}, ...
        {[0 1 0; 0 0 1; -1 -2 -3], [0 0; 1 0; 0 1], [1 0 0; 0 1 0], diag([5 2]), diag([1 0.5])}});

% maneuvering tests with the mariner model. They also plot and print.
x_ship = zeros(7, 1);
record(outdir, 'turncircle', 8, ...
       {{'mariner', x_ship, -15 * pi/180, 700, 100, 1}});
record(outdir, 'zigzag', 8, ...
       {{'mariner', x_ship, 0, 600, 10, 1}, ...
        {'mariner', x_ship, 0, 400, 10, 0.5, [10 10]}});
record(outdir, 'pullout', 3, {{'mariner', x_ship, 20 * pi/180, 1}});
close all;
rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
