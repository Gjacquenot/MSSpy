% Deterministic stand-in for randn(). randn('reset') restarts the sequence.
function r = randn(varargin)
  persistent k
  if isempty(k) || (nargin == 1 && ischar(varargin{1}))
    k = 0;
    if nargin == 1 && ischar(varargin{1}), return; end
  end
  if nargin == 0
    sizes = [1 1];
  elseif nargin == 1 && isscalar(varargin{1})
    sizes = [varargin{1} varargin{1}];
  elseif nargin == 1
    sizes = varargin{1};
  else
    sizes = [varargin{:}];
  end
  r = zeros(sizes);
  for i = 1:numel(r)
    k = k + 1;
    r(i) = 4 * (mod(k * 0.6180339887498949, 1) - 0.5);
  end
end
