function step(sys, t)
% Record the step response, as computed by the stubs of the examples.
y = zoh_lsim(sys.num{1}, sys.den{1}, t(2) - t(1), ones(size(t)));
add_lines(2, t, y);
end
