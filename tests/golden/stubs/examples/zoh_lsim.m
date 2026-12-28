function y = zoh_lsim(num, den, h, u)
% Response of the second-order num(s)/den(s), strictly proper, to a held input.
A = [-den(2) / den(1), -den(3) / den(1); 1, 0];
B = [1 / den(1); 0];
C = num(end-1:end);
M = expm(h * [A, B; 0, 0, 0]);
x = [0; 0];
y = zeros(1, numel(u));
for k = 1:numel(u)
  y(k) = C * x;
  x = M(1:2, 1:2) * x + M(1:2, 3) * u(k);
end
end
