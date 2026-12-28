function p = lsqcurvefit(F, p, x, y)
% Gauss-Newton with a numerical Jacobian, iterated to convergence.
for iteration = 1:100
  r = F(p, x) - y;
  J = zeros(numel(r), numel(p));
  for i = 1:numel(p)
    d = zeros(size(p));
    d(i) = 1e-6 * max(1, abs(p(i)));
    dr = F(p + d, x) - F(p - d, x);
    J(:, i) = dr(:) / (2 * d(i));
  end
  step = J \ r(:);
  p = p - reshape(step, size(p));
  if norm(step) < 1e-12, break; end
end
end
