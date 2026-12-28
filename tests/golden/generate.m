% Generate reference outputs by running the original MSS functions in GNU Octave.
% Run from the repository root:  octave-cli tests/golden/generate.m
root = pwd;
mss = fullfile(root, 'upstream', 'MSS');
addpath(genpath(fullfile(mss, 'LIBRARY')), fullfile(mss, 'GNC'), ...
        fullfile(mss, 'GNC', 'utils'), genpath(fullfile(mss, 'HYDRO')), ...
        genpath(fullfile(mss, 'CRAFT')), fullfile(mss, 'INS', 'functions'));
outdir = fullfile(root, 'tests', 'golden', 'data');

% Call the function `name` with each argument list and save inputs and outputs.
function record(outdir, name, nout, arglists)
  cases = cell(1, numel(arglists));
  for i = 1:numel(arglists)
    out = cell(1, nout);
    [out{:}] = feval(name, arglists{i}{:});
    cases{i} = struct();
    cases{i}.args = arglists{i};
    cases{i}.out = out;
  end
  fid = fopen(fullfile(outdir, [name '.json']), 'w');
  fprintf(fid, '%s\n', jsonencode(cases));
  fclose(fid);
end

vectors = {[1 2 3], [-0.5 0 4.25], [0 0 0], [1e-9 -1e6 pi]};
angles = {[0 0 0], [0.1 -0.2 0.3], [-3.0 1.4 2.9], [pi/2 -1.0 -pi/2], [3.1 0.5 -3.1]};
quats = {[1 0 0 0], [0 1 0 0], [0.5 0.5 0.5 0.5], [0.5 -0.5 0.5 -0.5], ...
         [1 2 -3 4] / norm([1 2 -3 4])};
rates = {[0 0 0], [0.1 -0.2 0.3], [5 6 -7]};
% longitude, latitude, height
llh = {[0 0 0], [0.18 1.107 45], [-2.1 -0.6 -120], [3.14 1.5 10000], [-3.14 -1.5 0]};
origin = [0.18 1.1 10];

args1 = @(list) cellfun(@(v) {v}, list, 'UniformOutput', false);
split = @(list) cellfun(@(v) num2cell(v), list, 'UniformOutput', false);

record(outdir, 'Smtrx', 1, args1(vectors));
record(outdir, 'Hmtrx', 1, args1(vectors));
record(outdir, 'vex', 1, args1(cellfun(@Smtrx, vectors, 'UniformOutput', false)));
record(outdir, 'quatprod', 1, {{quats{3}, quats{5}}, {quats{5}, quats{3}}, {quats{1}, quats{4}}});

wrap = [0, 1, -1, pi, -pi, 3*pi/2, 7.5, -100, 180, -180, 540];
record(outdir, 'ssa', 1, {{wrap}, {wrap, 'rad'}, {wrap, 'deg'}});
record(outdir, 'Rzyx', 1, split(angles));
record(outdir, 'R2euler', 3, args1(cellfun(@(a) Rzyx(a(1), a(2), a(3)), angles, 'UniformOutput', false)));
record(outdir, 'Tzyx', 1, split(cellfun(@(a) a(1:2), angles, 'UniformOutput', false)));
record(outdir, 'eulerang', 3, split(angles));
record(outdir, 'Rll', 1, split(cellfun(@(v) v(1:2), llh, 'UniformOutput', false)));

record(outdir, 'Rquat', 1, args1(quats));
record(outdir, 'Tquat', 1, args1([quats, rates]));
record(outdir, 'quatern', 3, args1(quats));
record(outdir, 'euler2q', 1, split(angles));
record(outdir, 'q2euler', 3, args1([quats, {2 * quats{5}}]));

% Vectors for QUEST: exact rotations of V, then a noisy measurement.
V = [1 0 1; 0 1 1; 0 0 1];
noise = 0.01 * [1 -2 0; 0 1 -1; 2 0 1];
pairs = {{Rzyx(0.1, -0.2, 0.3) * V, V}, {Rzyx(-3.0, 1.4, 2.9) * V, V}, ...
         {Rzyx(0.4, 0.5, -0.6) * V + noise, V}};
record(outdir, 'quest', 2, pairs);

mb = [0 0 0, 2 0 0, 0 1 0.5]';
rcamera = [10 -5 2]';
poses = {[1 2 3, 0.1 -0.2 0.3], [-4 0 7, -0.5 0.9 -2.5]};
args = cell(1, numel(poses));
for i = 1:numel(poses)
  p = poses{i};
  y = Rzyx(p(4), p(5), p(6)) * reshape(mb, 3, 3) + p(1:3)';
  args{i} = {y(:), mb, rcamera};
end
record(outdir, 'quest6dof', 3, args);

record(outdir, 'llh2ecef', 3, split(llh));
ecef = cell(1, numel(llh));
for i = 1:numel(llh)
  [x, y, z] = llh2ecef(llh{i}(1), llh{i}(2), llh{i}(3));
  ecef{i} = [x y z];
end
record(outdir, 'ecef2llh', 3, split([ecef, {[0 0 6400000], [0 0 -6400000]}]));

local = {[0 0 0], [100 -250 5], [-20000 30000 -400]};
record(outdir, 'flat2llh', 3, split(cellfun(@(v) [v origin], local, 'UniformOutput', false)));
record(outdir, 'llh2flat', 3, split(cellfun(@(v) [v origin], llh, 'UniformOutput', false)));

run(fullfile(root, 'tests', 'golden', 'generate_library.m'));
run(fullfile(root, 'tests', 'golden', 'generate_gnc.m'));
run(fullfile(root, 'tests', 'golden', 'generate_environment.m'));
run(fullfile(root, 'tests', 'golden', 'generate_craft.m'));
run(fullfile(root, 'tests', 'golden', 'generate_vessels.m'));
run(fullfile(root, 'tests', 'golden', 'generate_ins.m'));
run(fullfile(root, 'tests', 'golden', 'generate_snake.m'));
run(fullfile(root, 'tests', 'golden', 'generate_hydro.m'));
run(fullfile(root, 'tests', 'golden', 'generate_sim.m'));
run(fullfile(root, 'tests', 'golden', 'generate_fdi.m'));
run(fullfile(root, 'tests', 'golden', 'generate_examples.m'));
run(fullfile(root, 'tests', 'golden', 'generate_data.m'));
run(fullfile(root, 'tests', 'golden', 'generate_plots.m'));
run(fullfile(root, 'tests', 'golden', 'generate_example_plots.m'));
