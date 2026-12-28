function step(sys, t)
% Store the step response of a second-order transfer function.
global step_log
step_log{end + 1} = zoh_lsim(sys.num{1}, sys.den{1}, t(2) - t(1), ones(size(t)));
end
