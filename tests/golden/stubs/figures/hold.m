function hold(state)
global rec
rec.held{end + 1} = panel_key();
if nargin > 0 && strcmp(state, 'off')
  rec.held(strcmp(rec.held, panel_key())) = [];
end
end
