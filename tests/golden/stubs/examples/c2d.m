function [sys, M] = c2d(plant, Ts, method)
% First-order hold, as documented for MATLAB (Franklin's triangle hold).
assert(strcmp(method, 'foh'));
[n, m] = size(plant.b);
E = expm(Ts * [plant.a, plant.b, zeros(n, m); zeros(m, n + m), eye(m) / Ts; ...
               zeros(m, n + 2 * m)]);
Phi = E(1:n, 1:n);
G1 = E(1:n, n+1:n+m);
G2 = E(1:n, n+m+1:end);
sys = struct('a', Phi, 'b', G1 + Phi * G2 - G2, 'c', plant.c, ...
             'd', plant.d + plant.c * G2);
M = [];
end
