function sys = tf(num, den)
% MATLAB stores the numerator padded to the length of the denominator.
sys = struct();
sys.num = {[zeros(1, numel(den) - numel(num)), num(:)']};
sys.den = {den(:)'};
end
