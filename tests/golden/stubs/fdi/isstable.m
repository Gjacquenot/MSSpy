function out = isstable(sys)
out = all(real(roots(sys.den{1})) < 0);
end
