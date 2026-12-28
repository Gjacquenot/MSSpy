function varargout = figure(varargin)
% Select figure n, or open a new one, and record it for the plot references.
global rec
if nargin == 1 && isnumeric(varargin{1})
  n = varargin{1};
  if isfield(rec, 'offset'), n = n + rec.offset; end
else
  n = rec.last + 1;
end
if n ~= rec.figure
  rec.figure = n;
  rec.cell = [0 0 1 1];
end
rec.last = max(rec.last, n);
if nargout > 0, varargout = {n}; end
end
