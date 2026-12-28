function n = gcf()
global rec
if rec.figure == 0
  rec.figure = 1;
  rec.last = 1;
end
n = rec.figure;
if isfield(rec, 'offset'), n = n - rec.offset; end
end
