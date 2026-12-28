function sys = series(a, b)
sys = tf(conv(a.num{1}, b.num{1}), conv(a.den{1}, b.den{1}));
end
