% Record what retardation2ss gives with imp2ss and balmr of the MATLAB Robust
% Control Toolbox. Needs the toolbox, so CI does not run it. From the repository
% root, in MATLAB:  run('tests/toolbox/generate.m')
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
utils = fullfile(root, 'upstream', 'MSS', 'HYDRO', 'utils');
addpath(utils);

dT = 0.1;
A0 = [-0.5 2 0 0; -2 -0.5 0 0; 0 0 -1 4; 0 0 -4 -1];
B0 = [1; 0; 1; 0];
C0 = [3 0 2 0];
known = zeros(1, 200);
for i = 1:200
  known(i) = C0 * expm(A0 * (i - 1) * dT) * B0;
end

% damping in heave of the tanker, on equally spaced frequencies
s = load(fullfile(root, 'upstream', 'MSS', 'HYDRO', 'vessels_wamit', 'tanker.mat'));
w = s.vessel.freqs(1:end-1);
B33 = squeeze(s.vessel.B(3, 3, 1:end-1, 1));
grid = 0:0.02:w(end);
tanker = retardation(0:dT:59.9, grid, interp1(w, B33, grid));

names = {'known', 'negative', 'not_died_out', 'exponential', 'tanker_B33'};
inputs = {known, -known, known(1:60), exp(-3 * (0:9) * dT), tanker};
orders = {[2 4 10], 4, 4, 2, [3 6 12 30]};
frequencies = [0 0.25 0.5 1 1.5 2 3 4 6];

cases = {};
for i = 1:numel(names)
  K = inputs{i};
  scale = max(K);
  c = struct();
  c.name = names{i};
  c.K = K(:)';
  % the discrete-time model, before the inverse Tustin transform
  [a, b, cc, d] = imp2ss(K / scale, 0, 1, 1);
  markov = zeros(1, min(20, numel(K) - 1));
  x = b;
  for k = 1:numel(markov)
    markov(k) = cc * x;
    x = a * x;
  end
  c.imp2ss = struct('states', size(a, 1), 'D', d, 'markov', markov);
  c.models = {};
  for order = orders{i}
    [A, B, C, D] = retardation2ss(K, dT, order);
    H = zeros(size(frequencies));
    for k = 1:numel(frequencies)
      H(k) = C * ((1i * frequencies(k) * eye(size(A)) - A) \ B) + D;
    end
    c.models{end+1} = struct('order', order, 'states', size(A, 1), 'D', D, ...
                             'real', real(H), 'imag', imag(H));
  end
  cases{end+1} = c;
end

data = struct('dT', dT, 'frequencies', frequencies, 'cases', {cases});
fid = fopen(fullfile(root, 'tests', 'toolbox', 'retardation2ss.json'), 'w');
fprintf(fid, '%s\n', jsonencode(data));
fclose(fid);
