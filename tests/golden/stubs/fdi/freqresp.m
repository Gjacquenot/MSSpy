function h = freqresp(sys, w)
s = 1i * w(:);
h = polyval(sys.num{1}, s) ./ polyval(sys.den{1}, s);
end
