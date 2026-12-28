% Reference data for LIBRARY (and the HYDRO drag functions). Run by generate.m.
1;  % marks this file as a script, not a function

% Call a stateful object made by `factory` once per input.
function y = run_object(factory, inputs)
  update = factory();
  y = cell(1, numel(inputs));
  for i = 1:numel(inputs)
    y{i} = update(inputs{i});
  end
end
function y = makeIntegrator_run(h, x0, inputs)
  y = run_object(@() makeIntegrator(h, x0), inputs);
end
function y = makeLowPass_run(w_f, h, x0, inputs)
  y = run_object(@() makeLowPass(w_f, h, x0), inputs);
end
function x = rk4_linear(h, x, A)
  x = rk4(@(x, A) A * x, h, x, A);
end

A2 = [0 1; -4 -0.8];
A3 = [1 2 0; 0 3 1; 1 0 2];
matrices = {A2, A3, zeros(3), 10 * A2};

record(outdir, 'mssConstants', 1, {{}});
record(outdir, 'euler2', 1, {{[1 -2 3]', [0 1 2]', 0.1}});
record(outdir, 'rk4_linear', 1, {{0.1, [1 0]', A2}, {0.05, [1 2 3]', A3}});
record(outdir, 'invQR', 1, {{A2}, {A3}});
record(outdir, 'expm_squaresPade', 1, args1(matrices));
record(outdir, 'expm_taylor', 1, args1({A2, A3, zeros(3)}));

record(outdir, 'lowPassFilter', 2, {{1, 2, 3, 0.1}, {[1 2]', [3 -1]', [2 5]', 0.05}, ...
                                    {[1 2]', [3 -1]', diag([2 5]), 0.05}});
record(outdir, 'highPassFilter', 2, {{1, 2, 3, 0.1}, {[1 2]', [3 -1]', [2 5]', 0.05}});
record(outdir, 'notchFilter', 2, {{[0.2 -0.1]', 1.5, 2, 0.1, 0.05}, ...
                                  {[0.2 -0.1]', 1.5, 2, 0.1, 0.05, 'RK4'}, ...
                                  {[1 0.5 0.8 0.3]', 1.5, 2, 0.1, 0.05, 'IIR'}});
record(outdir, 'sawToothWave', 1, {{[0 1 pi 4 2*pi 7.5 -1]}});
record(outdir, 'waveFreqObserver', 2, {{[0 0 0]', 1.2, 2, 0.5, 0.1}, ...
                                       {[0.5 -0.2 -1.4]', 1.2, 2, 0.5, 0.1}});
record(outdir, 'makeIntegrator_run', 1, {{0.1, 0, {1, 2, -3}}, {0.5, [1 2]', {[1 1]', [0 -4]', [2 2]'}}});
record(outdir, 'makeLowPass_run', 1, {{2, 0.1, 0, {1, 2, -3}}, {[1 4]', 0.1, [1 2]', {[1 1]', [0 -4]'}}});

record(outdir, 'HMmsi', 1, {{[0.5 1.2 -0.7 0.3], [0.8 1.0 1.1 1.3]}, {2, 1.1}});
record(outdir, 'ISOmsi', 2, {{0.5}, {2}, {8}});

% Modeling
M6 = diag([100 120 130 20 30 40]); M6(1,5) = 5; M6(5,1) = 5; M6(2,6) = -3; M6(6,2) = -3;
nu6 = [1.5 -0.4 0.2 0.05 -0.1 0.3]';
record(outdir, 'm2c', 1, {{M6, nu6}, {M6([1 2 6], [1 2 6]), [1.5 -0.4 0.3]'}});
record(outdir, 'rbody', 2, {{100, 0.5, 1.2, 1.3, [0.1 -0.2 0.3]', [0.2 0.1 -0.3]'}});
record(outdir, 'spheroid', 2, {{0.8, 0.1, [0.1 -0.2 0.3]', [0 0 0.02]'}});
record(outdir, 'imlay61', 2, {{0.8, 0.1, nu6}, {2, 0.5, nu6, 0.3}});
record(outdir, 'addedMassSurge', 2, {{5000, 10}, {5000, 10, 1000}});
record(outdir, 'Gmtrx', 1, {{100, 60, 1.5, 40, -0.8, [0.5 0 -0.2]'}});
record(outdir, 'gvect', 1, {{1000, 990, 0.2, -0.3, [0.1 0 0.05]', [0 0.01 -0.02]'}});
record(outdir, 'gRvect', 1, {{1000, 990, Rzyx(-0.3, 0.2, 1), [0.1 0 0.05]', [0 0.01 -0.02]'}});
G6 = zeros(6); G6(3,3) = 600000; G6(4,4) = 1.5e6; G6(5,5) = 4e7;
record(outdir, 'Dmtrx', 1, {{[20 20 10], [0.3 0.4], M6, 0.2 * M6, [980 0 0 0.02 0 0 -0.01]'}, ...
                            {[100 100 10], [0.1 0.2], M6 * 1000, 200 * M6, G6}});

Gsub = zeros(6); Gsub(4,4) = 40; Gsub(5,5) = 60;
Gsurf = Gsub; Gsurf(3,3) = 900;
Dm = diag([10 30 80 4 9 12]);
record(outdir, 'modalFromMDG', 10, {{M6, Dm, Gsurf}, {M6, Dm, Gsub}});

record(outdir, 'coeffLiftDrag', 2, {{1.2, 0.5, 0.02, [-0.4 -0.1 0 0.1 0.6], 0}, ...
                                    {1.2, 0.5, 0.02, 0.3, 0.5}});
record(outdir, 'forceLiftDrag', 1, {{1.2, 0.5, 0.02, 0.15, 2}});
slow = [1 0.02 0.01 0 0.01 0.02]';
fast = [2 0.8 0.3 0 0.1 -0.2]';
record(outdir, 'crossFlowDrag', 1, {{20, 4, 2, fast}, {20, 4, 2, fast, 'Hoerner'}, ...
                                    {20, 4, 2, fast, 'cylinder'}, {2, 0.2, 0.2, slow, 'cylinder'}});
record(outdir, 'Hoerner', 1, {{0.001, 1}, {4, 2}, {3, 3}, {20, 1}});
record(outdir, 'cylinderDrag', 1, {{1, 1, [0 0.001 0]'}, {3, 1, [0 0.05 0.02]'}, ...
                                   {30, 1, [0 0.3 0]'}, {200, 1, [0 1 1]'}, {8, 2, [0 9 0]'}});
record(outdir, 'XuuITTC', 1, {{2, 1025, 10, 3, 1}, {0, 1025, 10, 3, 1, 0.5}, {-3, 1025, 50, 8, 3, []}});
record(outdir, 'thrConfig', 1, {{{'M', 'T', 0.5, -pi/2}, [0 5 -4 -4], [1 0 2 -2]}});
record(outdir, 'wageningen', 2, {{0.6, 0.8, 0.65, 4}, {0, 1.1, 0.55, 3}});
record(outdir, 'GM_surfaced2submerged', 3, {{100, 50, 0, 2, -0.5, -0.8, -0.3}, ...
                                            {100, 50, 1.5, 2, -0.5, -0.8, -0.3}});
