% Deterministic stand-in for rand(), so that Python can draw the same numbers.
% rand('reset') restarts the sequence. See tests/golden_utils.py:FakeRng.
function r = rand(varargin)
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
  for i = 1:numel(r)   % column-major
    k = k + 1;
    r(i) = mod(k * 0.6180339887498949, 1);
  end
end
