function bode(varargin)
% Record gain (dB) and phase (deg) of transfer functions given as {num, den}.
is_system = cellfun(@isstruct, varargin);
systems = varargin(is_system);
w = varargin{find(~is_system & cellfun(@isnumeric, varargin), 1)};
for i = 1:numel(systems)
  H = polyval(systems{i}.num{1}, 1i*w) ./ polyval(systems{i}.den{1}, 1i*w);
  subplot(2, 1, 1); hold on; add_lines(2, w, 20*log10(abs(H)));
  subplot(2, 1, 2); hold on; add_lines(2, w, unwrap(angle(H)) * 180/pi);
end
end
