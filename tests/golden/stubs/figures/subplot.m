function varargout = subplot(m, n, p)
% Record the panel as fractions [top left bottom right] of the figure.
global rec
if nargin == 1
  digits = num2str(m) - '0';
  m = digits(1);
  n = digits(2);
  p = digits(3);
end
rows = floor((p - 1) / n);
cols = mod(p - 1, n);
rec.cell = [min(rows) / m, min(cols) / n, (max(rows) + 1) / m, (max(cols) + 1) / n];
varargout = cell(1, nargout);
end
