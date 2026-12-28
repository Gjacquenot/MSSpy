function varargout = yline(y, varargin)
global rec
if rec.figure == 0
  rec.figure = 1;
  rec.last = 1;
end
rec.hlines{end + 1} = struct('figure', rec.figure, 'cell', rec.cell, 'y', y);
varargout = num2cell(1:nargout);
end
