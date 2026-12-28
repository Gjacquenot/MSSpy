function y = tustin_lsim(num, den, h, u)
% Response of (b1 s + b0)/(s^2 + a1 s + a0) discretized with Tustin's method.
K = 2 / h;
d = [1, -1];   % z - 1
s = [1, 1];    % z + 1
numz = num(1) * K * conv(d, s) + num(2) * conv(s, s);
denz = K^2 * conv(d, d) + den(2) * K * conv(d, s) + den(3) * conv(s, s);
y = filter(numz / denz(1), denz / denz(1), u);
end
