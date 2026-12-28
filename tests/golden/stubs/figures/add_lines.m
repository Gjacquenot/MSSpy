function add_lines(varargin)
% Record one line per column of the data of a plot or plot3 call.
global rec
dims = varargin{1};
args = varargin(2:end);
if rec.figure == 0  % plot without a figure opens figure 1
  rec.figure = 1;
  rec.last = 1;
end
if ~any(strcmp(rec.held, panel_key()))  % plot replaces what is not held
  keep = cellfun(@(line) ~strcmp(line.key, panel_key()), rec.lines);
  rec.lines = rec.lines(keep);
end
i = 1;
while i <= numel(args)
  if ~ischar(args{i})
    data = args(i:i+dims-1);
    n = numel(data{1});
    for k = 1:dims
      if isvector(data{k})
        data{k} = data{k}(:);
        n = numel(data{k});
      end
    end
    for k = 1:dims  % rows are plotted against a vector of the same length
      if size(data{k}, 1) ~= n && size(data{k}, 2) == n
        data{k} = data{k}.';
      end
    end
    columns = max(cellfun(@(d) size(d, 2), data));
    for c = 1:columns
      values = cell(1, dims);
      for k = 1:dims
        values{k} = data{k}(:, min(c, size(data{k}, 2))).';
      end
      samples = numel(values{1});
      if isfield(rec, 'thin') && samples > 101  % tests thin the same way
        index = floor(((0:100) * (samples - 1) + 50) / 100) + 1;
        values = cellfun(@(v) v(index), values, 'UniformOutput', false);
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
