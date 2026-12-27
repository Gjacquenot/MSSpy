% Generate reference outputs by running the original MSS functions in GNU Octave.
% Run from the repository root:  octave-cli tests/golden/generate.m
root = pwd;
addpath(fullfile(root, 'upstream', 'MSS', 'LIBRARY', 'kinematics'));
outdir = fullfile(root, 'tests', 'golden', 'data');

function write_cases(outdir, name, cases)
  fid = fopen(fullfile(outdir, [name '.json']), 'w');
  fprintf(fid, '%s\n', jsonencode(cases));
  fclose(fid);
end

% Smtrx
inputs = {[1 2 3], [-0.5 0 4.25], [0 0 0], [1e-9 -1e6 pi]};
cases = struct('a', {}, 'S', {});
for i = 1:numel(inputs)
  cases(i).a = inputs{i};
  cases(i).S = Smtrx(inputs{i});
end
write_cases(outdir, 'Smtrx', cases);

% ssa
angles = [0, 1, -1, pi, -pi, 3*pi/2, 7.5, -100, 180, -180, 540];
units = {'rad', 'deg'};
cases = struct('unit', {}, 'angle', {}, 'wrapped', {});
for i = 1:numel(units)
  cases(i).unit = units{i};
  cases(i).angle = angles;
  cases(i).wrapped = ssa(angles, units{i});
end
write_cases(outdir, 'ssa', cases);
