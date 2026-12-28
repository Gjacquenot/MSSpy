function varargout = plot3(varargin)
add_lines(3, varargin{:});
varargout = num2cell(1:nargout);
end
