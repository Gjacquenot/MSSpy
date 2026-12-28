function varargout = set(varargin)
% Record only the reversed axes.
global rec
for i = 2:nargin-1
  if ischar(varargin{i}) && any(strcmp(varargin{i}, {'YDir', 'ZDir'})) ...
      && strcmp(varargin{i+1}, 'reverse')
    rec.reversed{end + 1} = struct('figure', rec.figure, 'cell', rec.cell, ...
                                   'axis', lower(varargin{i}(1)));
  end
end
varargout = cell(1, nargout);
end
