% Stand-in for lqr() of the Octave control package, which CI does not install.
% The stabilizing Riccati solution comes from the stable subspace of the
% Hamiltonian matrix.
function [K, P, E] = lqr(A, B, Q, R)
  n = size(A, 1);
  [V, D] = eig([A, -B * (R \ B'); -Q, -A']);
  stable = real(diag(D)) < 0;
  P = real(V(n+1:2*n, stable) / V(1:n, stable));
  P = (P + P') / 2;
  K = R \ (B' * P);
  E = eig(A - B * K);
end
