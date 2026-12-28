function varargout = plot(varargin)
% No plots in the reference runs; the arguments are logged for those that need them.
global plot_log
plot_log{end + 1} = varargin;
if nargout > 0, varargout = cell(1, nargout); end
end
