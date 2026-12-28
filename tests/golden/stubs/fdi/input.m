function answer = input(varargin)
% Answers the prompts of the FDI toolbox from a queue; RETURN when it is empty.
global fdi_answers
if isempty(fdi_answers)
  answer = '';
else
  answer = fdi_answers{1};
  fdi_answers(1) = [];
end
end
