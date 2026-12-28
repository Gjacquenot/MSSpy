% Reference data for the figures of the examples and demos. Run by generate.m,
% after generate_examples.m, whose cases and ex_case it uses.
1;  % marks this file as a script, not a function

% Record what ex_case draws, with the long lines thinned.
function out = ex_draw(name, edits, tail, helpers)
  global rec
  rec = struct('figure', 0, 'last', 0, 'cell', [0 0 1 1], 'lines', {{}}, ...
               'held', {{}}, 'reversed', {{}}, 'hlines', {{}}, 'offset', 0, ...
               'thin', true);
  ex_case(name, edits, tail, helpers, {}, 1);
  lines = cellfun(@(l) rmfield(l, 'key'), rec.lines, 'UniformOutput', false);
  out = struct('lines', {lines}, 'hlines', {rec.hlines});
end

global example_source
example_source = fullfile(mss, 'mssExamples');
stubs = fullfile(fileparts(mfilename('fullpath')), 'stubs');
addpath(stubs, fullfile(stubs, 'fdi', ''), '-begin');
addpath(fullfile(stubs, 'examples'), '-begin');
addpath(example_source, fullfile(example_source, 'data'));
addpath(fullfile(stubs, 'figures'), '-begin');

% Scripts that draw nothing, or whose bode needs a toolbox (exRRD1)
no_plots = {'exAUVHydrostatics', 'exShipHydrostatics', 'exBoxShapedShip', ...
            'exQuest', 'exLQR', 'exLQtrack', 'exObsCtr', 'exRRD1'};
offset = @(n) sprintf('global rec; rec.offset = %d; ', n);
records = struct();
all_cases = [cases, more_cases];
for i = 1:numel(all_cases)
  [name, edits, tail, helpers] = all_cases{i}{1:4};
  if any(strcmp(name, no_plots)), continue; end
  switch name
    case {'exHybridPath', 'exPlotGM'}
      edits = {};
      tail = '';
    case 'exWOPC'
      keep = cellfun(@(e) isempty(strfind(e{1}, 'plotWOPC')), edits);
      edits = edits(keep);
      helpers = {'plotWOPC', 'draw_arrow'};
      tail = '';
    case 'exUSVgyrostab'
      helpers{end + 1} = 'plotMotions';
      tail = '';
    case 'exManeuveringModel'
      edits = {{'rng(1);', 'rand(''reset'');'}, ...
               {'T_final = 300;', 'T_final = 60;'}};
      tail = '';
    case 'exTurnCircle'
      text = '[t,u,v,r,x,y,psi,U] = turncircle(''container''';
      edits = {{text, [offset(2) text]}};
    case 'exZigZag'
      edits = {{'t_final = 600;', 't_final = 300;'}, ...
               {'t_final = 100;', 't_final = 40;'}, ...
               {'zigzag(''container''', [offset(2) 'zigzag(''container''']}, ...
               {'zigzag6dof(''remus100''', ...
                [offset(4) 'zigzag6dof(''remus100''']}};
      tail = '';
    case 'exPullout'
      text = '[t,r1,r2] = pullout(''tanker''';
      edits = {{text, [offset(1) text]}};
    case {'exResonance', 'exMDS', 'exPlotRAO', 'exNomoto', 'exRRD2', ...
          'exWaveForceRAO', 'exWaveMotionRAO'}
      tail = '';
  end
  [~, key] = fileparts(name);
  variant = 1;
  while isfield(records, sprintf('%s_%d', key, variant))
    variant = variant + 1;
  end
  records.(sprintf('%s_%d', key, variant)) = ex_draw(name, edits, tail, helpers);
end

rmpath(stubs, fullfile(stubs, 'fdi'), fullfile(stubs, 'examples'), ...
       fullfile(stubs, 'figures'), example_source, ...
       fullfile(example_source, 'data'));
fid = fopen(fullfile(outdir, 'example_plot_case.json'), 'w');
fprintf(fid, '%s\n', jsonencode(records));
fclose(fid);
