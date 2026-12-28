function p = ginput()
% Answers the mouse clicks of EditAB from a queue; all data when it is empty.
global fdi_clicks
if isempty(fdi_clicks)
  p = [0; 100];
else
  p = fdi_clicks{1};
  fdi_clicks(1) = [];
end
end
