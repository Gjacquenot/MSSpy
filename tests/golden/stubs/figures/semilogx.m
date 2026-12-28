function varargout = semilogx(varargin)
add_lines(2, varargin{:});
varargout = num2cell(1:nargout);
end
