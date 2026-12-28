function [x, J] = quadprog(H, f, varargin)
% Without constraints the minimum is where the gradient vanishes.
f = f(:);
x = -(H \ f);
J = 0.5 * x' * H * x + f' * x;
end
