function add_lines(varargin)
% Record one line per column of the data of a plot or plot3 call.
global rec
dims = varargin{1};
args = varargin(2:end);
if ~any(strcmp(rec.held, panel_key()))  % plot replaces what is not held
  keep = cellfun(@(line) ~strcmp(line.key, panel_key()), rec.lines);
  rec.lines = rec.lines(keep);
end
i = 1;
while i <= numel(args)
  if ~ischar(args{i})
    data = args(i:i+dims-1);
    for k = 1:dims
      if isvector(data{k}), data{k} = data{k}(:); end
    end
    columns = max(cellfun(@(d) size(d, 2), data));
    for c = 1:columns
      values = cell(1, dims);
      for k = 1:dims
        values{k} = data{k}(:, min(c, size(data{k}, 2)))';
      end
      rec.lines{end + 1} = struct('figure', rec.figure, 'cell', rec.cell, ...
                                  'key', panel_key(), 'data', {values});
    end
    i = i + dims;
  elseif ~isempty(regexp(args{i}, '^[-:.ox+*sd^v<>phrgbcmykw]+$', 'once'))
    i = i + 1;  % a line style
  else
    i = i + 2;  % a property and its value
  end
end
end
