% Reference data for the data scripts, nomoto and waveresponse345.
% Run by generate.m.
1;  % marks this file as a script, not a function

% All the variables a script leaves behind, without the constants structure and
% the text that config_parameters prints.
function xx_out = vars_case(xx_file)
  run(xx_file);
  xx_names = who();
  xx_out = struct();
  for xx_i = 1:numel(xx_names)
    if ~any(strcmp(xx_names{xx_i}, {'constant', 'MRB'})) && ...
       ~strncmp(xx_names{xx_i}, 'xx_', 3)
      xx_out.(xx_names{xx_i}) = eval(xx_names{xx_i});
    end
  end
end

% Run the body of the function in `xx_file`, which only plots, with the
% arguments set by `xx_setup`, and return the variables `xx_names`.
function xx_out = body_case(xx_file, xx_setup, xx_names)
  xx_text = strrep(fileread(xx_file), "\r", '');
  xx_text = regexprep(xx_text, '^function [^\n]*', '', 'once', 'lineanchors');
  eval([xx_setup "\n" xx_text]);
  xx_out = struct();
  for xx_i = 1:numel(xx_names)
    xx_out.(xx_names{xx_i}) = eval(xx_names{xx_i});
  end
end

% The RAOs of the naval vessel, every sixth frequency.
function out = rao_case(file)
  run(file);
  out = struct('Freq', RAO.Freq, 'Dir', RAO.Dir, 'Vel', RAO.Vel);
  for i = 1:6
    out.Amp{i} = RAO.Amp{i}(1:6:end, :, :);
    out.Phase{i} = RAO.Phase{i}(1:6:end, :, :);
  end
end

plot_stubs = fullfile(fileparts(mfilename('fullpath')), 'stubs', 'plots');
addpath(plot_stubs, '-begin');

models = fullfile(mss, 'CRAFT', 'SHIP', 'models');
wamit = fullfile(mss, 'HYDRO', 'vessels_wamit');
scripts = {fullfile(models, 'shipModels', 'dataContainer.m'), ...
           fullfile(models, 'shipModels', 'dataSpirit.m'), ...
           fullfile(models, 'shipModels', 'dataPretoria.m'), ...
           fullfile(models, 'shipModels', 'dataCaptPlaush.m'), ...
           fullfile(wamit, 'fpso_wamitData', 'config_parameters.m'), ...
           fullfile(wamit, 'semisub_wamitData', 'config_parameters.m'), ...
           fullfile(wamit, 'tanker_wamitData', 'config_parameters.m')};
cases = cell(1, numel(scripts));
for i = 1:numel(scripts)
  % The path is recorded relative to the repository, to be machine independent.
  cases{i} = struct('args', {{strrep(scripts{i}, [mss filesep], '')}}, ...
                    'out', {{vars_case(scripts{i})}});
end
fid = fopen(fullfile(outdir, 'vars_case.json'), 'w');
fprintf(fid, '%s\n', jsonencode(cases));
fclose(fid);

wave = fullfile(mss, 'LIBRARY', 'environment', 'waveresponse345.m');
waves = {[2, 75*pi/180, 10, 0.2, 6, 1, 0.65, 5, 82.8, 19.2, 6], ...  % header example
         [1, pi, 6, 0.1, 9, 0.8, 0.8, 8, 200, 32, 10], ...   % head seas
         [1.5, 30*pi/180, 14, 0.05, 5, 2, 0.55, 3, 40, 9, 2]};  % following seas
cases = cell(1, numel(waves));
for i = 1:numel(waves)
  setup = sprintf(['v = [%s]; a = v(1); beta = v(2); T_0 = v(3); zeta4 = v(4); ' ...
                   'T4 = v(5); GMT = v(6); Cb = v(7); U = v(8); L = v(9); ' ...
                   'B = v(10); T = v(11);'], sprintf('%.17g ', waves{i}));
  cases{i} = struct('args', {{waves{i}}}, ...
                    'out', {{body_case(wave, setup, {'t', 'z', 'phi', 'theta'})}});
end
fid = fopen(fullfile(outdir, 'waveresponse345.json'), 'w');
fprintf(fid, '%s\n', jsonencode(cases));
fclose(fid);

ships = {[118, 7.8, 18.5, 0.185], [-124.1, 16.4, 46.0, -0.019]};
cases = cell(1, numel(ships));
for i = 1:numel(ships)
  setup = sprintf('T1 = %.17g; T2 = %.17g; T3 = %.17g; K = %.17g;', ships{i});
  cases{i} = struct('args', {{ships{i}}}, ...
                    'out', {{body_case(fullfile(mss, 'GNC', 'nomoto.m'), setup, ...
                                       {'w', 'mag1', 'mag2', 'phase1', 'phase2'})}});
end
fid = fopen(fullfile(outdir, 'nomoto.json'), 'w');
fprintf(fid, '%s\n', jsonencode(cases));
fclose(fid);

rao = fullfile(models, 'navalVesselRAOs', 'forceRAO_navalvessel.m');
fid = fopen(fullfile(outdir, 'forceRAO_navalvessel.json'), 'w');
fprintf(fid, '%s\n', jsonencode({struct('out', {{rao_case(rao)}})}));
fclose(fid);

rmpath(plot_stubs);
