function varargout = clf(varargin)
global rec
keep = cellfun(@(line) line.figure ~= rec.figure, rec.lines);
rec.lines = rec.lines(keep);
rec.cell = [0 0 1 1];
varargout = cell(1, nargout);
end
