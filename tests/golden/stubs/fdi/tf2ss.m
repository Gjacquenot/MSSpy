function [A, B, C, D] = tf2ss(num, den)
% Controllable canonical form, as documented for MATLAB.
n = numel(den) - 1;
num = num / den(1);
den = den / den(1);
A = [-den(2:end); eye(n - 1, n)];
B = eye(n, 1);
C = num(2:end) - num(1) * den(2:end);
D = num(1);
end
