% Reference data for the simulation scripts. Run by generate.m.
% The SIM*.m scripts return nothing, so their main loops are rebuilt as
% functions: the text before the post-processing, with a shorter run.
1;  % marks this file as a script, not a function

% `edits` holds pairs of regular expression and replacement
function upstream_loop(folder, file, name, outputs, cut, edits)
  text = strrep(fileread(file), sprintf('\r'), '');
  stop = regexp(text, cut, 'once', 'lineanchors');
  assert(~isempty(stop), '%s: no match for %s', name, cut);
  text = text(1:stop-1);
  header = sprintf('function [%s] = %s()', strjoin(outputs, ', '), name);
  if isempty(regexp(text, '^function', 'once', 'lineanchors'))
    text = [header sprintf('\n') text];  % a script, not a function
  end
  edits = [{'^function[^\n]*', header, '^ *(clearvars|close all);', ''}, edits];
  for i = 1:2:numel(edits)
    text = regexprep(text, edits{i}, edits{i+1}, 'lineanchors', 'dotexceptnewline');
  end
  fid = fopen(fullfile(folder, [name '.m']), 'w');
  fprintf(fid, '%s\nend\n', text);
  fclose(fid);
end

% Run the loop and save every `step`-th row of its tables.
function record_sim(outdir, folder, craft, script, T_final, step, tables, edits, varargin)
  name = ['sim_' script(4:end)];
  if ~isempty(varargin), name = [name '_' varargin{1}]; end
  edits = [{'^T_final *= *[0-9]+;', sprintf('T_final = %g;', T_final), ...
            '^ *T_final *= *[0-9]+;', sprintf('T_final = %g;', T_final)}, edits];
  upstream_loop(folder, fullfile(craft, [script '.m']), name, tables, ...
                '^ *%% +PLOTS', edits);
  rand('reset');
  randn('reset');
  out = cell(1, numel(tables));
  [out{:}] = feval(name);
  for i = 1:numel(out)
    out{i} = out{i}(1:step:end, :);
  end
  fid = fopen(fullfile(outdir, [name '.json']), 'w');
  fprintf(fid, '%s\n', jsonencode(struct('T_final', T_final, 'step', step, ...
                                         'out', {out})));
  fclose(fid);
end

addpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
folder = tempname();
mkdir(folder);
addpath(folder);
auv = fullfile(mss, 'CRAFT', 'AUV');
ship = fullfile(mss, 'CRAFT', 'SHIP');
no_menu = {'^ *displayControlMethod[^\n]*', ''};

record_sim(outdir, folder, auv, 'SIMdsrv', 320, 100, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMclarke83', 30, 25, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMcontainer', 30, 10, {'simdata1', 'simdata2'}, no_menu);
record_sim(outdir, folder, ship, 'SIMfrigate', 120, 50, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMzeefakkel', 120, 50, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMnavalvessel', 30, 25, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMnorthernClipper', 40, 10, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMtanker', 650, 100, {'simdata'}, no_menu);
record_sim(outdir, folder, ship, 'SIMsemisub', 120, 20, {'simdata'}, no_menu);
for flag = 1:2
  edits = [{'ControlFlag *= *controlMethod\(methods\);', sprintf('ControlFlag = %d;', flag)}, no_menu];
  record_sim(outdir, folder, ship, 'SIMmariner', 130, 50, {'simdata'}, edits, sprintf('%d', flag));
end

ins = fullfile(mss, 'INS');
no_seed = {'^ *rng\(1\);[^\n]*', ''};
for flag = 1:2
  edits = [no_seed, {'^headingFlag *= *1;', sprintf('headingFlag = %d;', flag)}];
  record_sim(outdir, folder, ins, 'SIMquatMEKF', 1.5, 5, {'simdata'}, edits, sprintf('%d', flag));
  record_sim(outdir, folder, ins, 'SIMquatObserver', 1.5, 5, {'simdata'}, edits, sprintf('%d', flag));
end
record_sim(outdir, folder, ins, 'SIMaidedINSheave', 2, 50, {'simdata', 'posdata'}, ...
           {'^displayMethod[^\n]*', ''});

% the choices of the two menus
attitudes = {'compass', 'ahrs'};
aidings = {'position', 'position_velocity'};
for i = 1:2
  for j = 1:2
    choice = sprintf('attitudeMethod = ''%s''; aidingMethod = ''%s'';', attitudes{i}, aidings{j});
    record_sim(outdir, folder, ins, 'SIMaidedINSeuler', 1, 50, ...
               {'navEstimateData', 'attitudeData', 'arsBiasEstimateData', 'positionData'}, ...
               {'^\[attitudeMethod, aidingMethod\] = displayMethod[^\n]*', choice}, ...
               sprintf('%d%d', i, j));
  end
end
% attitudeFlag, velFlag, applicationFlag, pseudoFlag
choices = {[2 0 0 0], [1 1 1 0], [2 1 1 1], [1 0 0 0]};
for i = 1:numel(choices)
  choice = sprintf('attitudeFlag = %d; velFlag = %d; applicationFlag = %d; pseudoFlag = %d;', choices{i});
  record_sim(outdir, folder, ins, 'SIMaidedINSquat', 1, 50, {'simdata', 'posdata'}, ...
             {'^\[attitudeFlag,velFlag,applicationFlag,pseudoFlag\][^;]*;', choice}, ...
             sprintf('%d', i));
end

rmpath(folder);
rmpath(fullfile(fileparts(mfilename('fullpath')), 'stubs'));
