% Reference data for the HYDRO tools. Run by generate.m.
1;  % marks this file as a script, not a function

addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));

% wamit2vessel saves a MAT-file beside itself, so a copy outside the submodule
% is run. A subsample of the large tables is recorded.
global wamit_source
wamit_source = fullfile(root, 'upstream', 'MSS', 'HYDRO', 'vessels_wamit');
tmp = tempname();
mkdir(tmp);
copyfile(fullfile(wamit_source, 'wamit2vessel.m'), tmp);
addpath(tmp, '-begin');

function out = wamit_case(name, T_draught, Lpp, Boa)
  global wamit_source
  v = wamit2vessel(fullfile(wamit_source, [name '_wamitData'], name), ...
                   T_draught, Lpp, Boa, '0000', ...
                   default_T(name), [0 0.1 0], [5 0 0]);
  f = 1:12:numel(v.freqs);
  r = 1:12:numel(v.motionRAO.w);
  h = [1 4 10 19 20 27 36];
  out = struct('main', rmfield(v.main, 'name'), 'MRB', v.MRB, 'r_bB', v.r_bB, ...
      'r_bG', v.r_bG, 'freqs', v.freqs, 'headings', v.headings, ...
      'A', v.A(:,:,f), 'B', v.B(:,:,f), 'C', v.C(:,:,1), 'Cpages', size(v.C, 3));
  out.motion_w = v.motionRAO.w;
  out.force_w = v.forceRAO.w;
  out.drift_w = v.drift.w;
  for i = 1:6
    out.motion_amp{i} = v.motionRAO.amp{i}(r,h);
    out.motion_phase{i} = v.motionRAO.phase{i}(r,h);
    out.force_amp{i} = v.forceRAO.amp{i}(r,h);
    out.force_phase{i} = v.forceRAO.phase{i}(r,h);
  end
  for i = 1:3
    out.drift_coeff{i} = v.drift.coeff{i}(1:12:end,h);
  end
  out.powerBased = rmfield(v.powerBased, 'spectrumType');
end
function T = default_T(name)
  T = struct('tanker', [49.6 3.6 4.5], 'fpso', [22.7 3.1 3.4], ...
             'semisub', [6.1 3.1 3.1]).(name);
end
record(outdir, 'wamit_case', 1, ...
       {{'tanker', 10, 246, 46}, {'fpso', 12, 200, 44}, {'semisub', 21, 84.6, 58}});

% FRC file alternative 1, with the other tanker files
function [MRB, r_bG, m, CG] = wamit_frc_case(frc, T_draught, Lpp, Boa)
  global wamit_source
  folder = tempname();
  mkdir(folder);
  extensions = {'.1', '.3', '.4', '.9', '.out', '.pot'};
  for k = 1:numel(extensions)
    copyfile(fullfile(wamit_source, 'tanker_wamitData', ['tanker' extensions{k}]), folder);
  end
  fid = fopen(fullfile(folder, 'tanker.frc'), 'w');
  fprintf(fid, '%s\n', strsplit(frc, '|'){:});
  fclose(fid);
  v = wamit2vessel(fullfile(folder, 'tanker'), T_draught, Lpp, Boa, '0000', ...
                   default_T('tanker'), [0 0.1 0], [5 0 0]);
  MRB = v.MRB; r_bG = v.r_bG; m = v.main.m; CG = v.main.CG;
end
record(outdir, 'wamit_frc_case', 4, ...
       {{'title|1 0 1 1 0 0 0 0 1|2.5|17 0 1.5|0 64 0|0 0 66|0', 10, 246, 46}});
rmpath(tmp);

function [T, zeta] = dp_case(file, model)
  data = load(resolveHydroVesselFile(file), 'vessel');
  vessel = data.vessel;
  if model
    vessel = computeManeuveringModel(vessel, 1.0);
  end
  [T, zeta] = DPperiods(vessel);
end
record(outdir, 'dp_case', 2, {{'supply.mat', 0}, {'supply.mat', 1}});

function [summary, M, D, G, hasForceRAO] = check_case(file)
  [summary, model, hasForceRAO] = checkHydroVessel(file);
  summary = summary([1 3 4]);
  M = model.M; D = model.D; G = model.G;
end
record(outdir, 'check_case', 5, ...
       {{'supply.mat'}, {'otter_80kg.mat'}, {'blueROV2.mat'}, {'LAUV_marie.mat'}});

% transfer function fits of a noisy-free third-order system, a damping curve and
% an unstable system, whose poles the Gauss-Newton fit mirrors
addpath(fullfile(mss, 'FDI_TOOLBOX'));
w = (0.1:0.1:6)';
s = 1i * w;
H = polyval([2 1], s) ./ polyval([1 2 3 1], s) + 0.01 * cos(3 * w);
U = 1 ./ polyval([1 -0.4 2], s);
function [Num, Den, re, im, stable] = fit_case(w, H_re, H_im, varargin)
  [Num, Den, Fresp_hat, stable] = fit_siso_fresp(w, H_re + 1i * H_im, varargin{:});
  re = real(Fresp_hat); im = imag(Fresp_hat);
end
record(outdir, 'fit_case', 5, ...
       {{w, real(H), imag(H), ones(size(w)), 1, 3, 1, 0}, ...
        {w, real(H), imag(H), [], 1, 3, 2, 5}, ...
        {w, real(H), imag(H), ones(size(w)), 2, 3, 3, 20}, ...
        {w, real(H), imag(H), 1 ./ (1 + w), 2, 3, 1, 0}, ...
        {w, real(U), imag(U), ones(size(w)), 0, 2, 3, 20}});

% gdf_waterline on panels that cross the waterline in every way, and on the
% tanker, of which every 25th panel is recorded
function [panels, count] = waterline_case(quads, draft, every)
  file = [tempname() '.gdf'];
  if ischar(quads)
    copyfile(quads, file);
  else
    fid = fopen(file, 'w');
    fprintf(fid, 'Test hull\n1.0 9.80665\n0 1\n%d\n', size(quads, 1));
    fprintf(fid, [repmat(' %.17g', 1, 12) '\n'], quads.');
    fclose(fid);
  end
  gdf_waterline(file, draft, false);
  fid = fopen([file(1:end-4) 'new.gdf']);
  for i = 1:4, header = fgetl(fid); end
  panels = reshape(fscanf(fid, '%f'), 12, []).';
  fclose(fid);
  count = size(panels, 1);
  panels = panels(1:every:end, :);
end
% with a draft of 5 m and a lowest vertex at z = -5, z is left as it is
quads = [0 4 -5,  10 4 -5,  10 4 0,   0 4 0;    % wholly below
         0 4 -5,  10 4 -5,  10 4 5,   0 4 5;    % two vertices below
         0 4 -5,  10 4 5,   5 4 8,    0 4 5;    % one: a triangle
         0 4 -5,  10 4 -5,  10 4 5,   0 4 -1;   % three: five corners
         0 4 -5,  10 4 0,   10 4 5,   0 4 5;    % a vertex on the waterline
         0 4 -3,  10 4 3,   5 4 -1,   5 4 -1;   % a triangle, crossing
         0 4 0,   10 4 0,   10 4 5,   0 4 5;    % an edge on the waterline
         0 4 1,   10 4 1,   10 4 6,   0 4 6];   % wholly above
tanker = fullfile(mss, 'HYDRO', 'vessels_wamit', 'tanker_wamitData', 'tanker.gdf');
record(outdir, 'waterline_case', 2, {{quads, 5, 1}, {quads, 3, 1}, {tanker, 7, 25}});

t = (0:0.5:10)';
B = exp(-w) .* w.^2;
B3 = zeros(6, 6, numel(w)); B3(3,3,:) = B; B3(1,5,:) = -2 * B;
record(outdir, 'retardation', 1, {{t, w, B}, {t, w, B3, 3, 3}, {t, w, B3, 1, 5}});
record(outdir, 'imp2svd', 1, {{exp(-t') .* cos(t')}, {[1 0.5 0.25 0.125]'}});

function [A, B] = abc_case(file, theory)
  data = load(resolveHydroVesselFile(file), 'vessel');
  [A, B] = ABCtransform(data.vessel, theory, 0);
  A = A(1:2,1:2,1:10:end); B = B(1:2,1:2,1:10:end);
end
record(outdir, 'abc_case', 2, {{'supply.mat', 'veres'}, {'supply.mat', 'capytaine'}});

rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
