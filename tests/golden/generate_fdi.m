% Reference data for FDI_TOOLBOX and vessel2ss. Run by generate.m.
1;  % marks this file as a script, not a function

% The toolbox is interactive and uses the Control System Toolbox: the stubs
% answer its questions, hide its plots and stand in for tf, freqresp and tf2ss.
addpath(fullfile(mss, 'FDI_TOOLBOX'));
fdi_stubs = fullfile(fileparts(mfilename('fullpath')), 'stubs', 'fdi');
addpath(fdi_stubs, fullfile(fdi_stubs, '..', 'plots'), '-begin');

% clicks and answers are the replies to ginput and input, in order
function [num, den, Ainf_hat] = fdi_case(file, dof, AinfFlag, method, clicks, answers)
  global fdi_clicks fdi_answers
  fdi_clicks = clicks;
  fdi_answers = answers;
  data = load(resolveHydroVesselFile(file), 'vessel');
  v = data.vessel;
  n = numel(v.freqs);
  W = v.freqs(1:n-1)';
  A = reshape(v.A(dof(1),dof(2),1:n-1), n-1, 1);
  B = reshape(v.B(dof(1),dof(2),1:n-1), n-1, 1);
  Ainf = v.A(dof(1),dof(2),n) * AinfFlag;
  opt = struct('OrdMax', 20, 'AinfFlag', AinfFlag, 'Method', method, ...
               'Iterations', 20, 'LogLin', 1, 'wsFactor', 0.1, ...
               'wminFactor', 0.1, 'wmaxFactor', 5);
  [Krad, Ainf_hat] = FDIRadMod(W, A, Ainf, B, opt, dof);
  num = Krad.num{1};
  den = Krad.den{1};
end
record(outdir, 'fdi_case', 3, ...
       {{'fpso.mat', [3 3], 1, 2, {}, {}}, {'fpso.mat', [3 3], 0, 2, {}, {}}, ...
        {'supply.mat', [1 1], 1, 2, {[0.2; 2.5]}, {}}, ...
        {'supply.mat', [3 3], 1, 2, {[0.2; 2.5], [0.5; 1.2]}, {'y', ''}}, ...
        {'supply.mat', [3 3], 1, 2, {}, {'', 4}}, ...
        {'supply.mat', [5 5], 0, 1, {[0.1; 2.0]}, {}}, ...
        {'supply.mat', [3 5], 1, 3, {[0.1; 2.0]}, {}}});

function out = vessel2ss_case(file, veres, wmax)
  global fdi_clicks fdi_answers
  fdi_clicks = repmat({[0; wmax]}, 1, 12);
  fdi_answers = {};
  if veres  % order 4 throughout: the higher orders are ill-conditioned
    fdi_answers = repmat({'', 4, ''}, 1, 10);
  end
  data = load(resolveHydroVesselFile(file), 'vessel');
  vessel = data.vessel;
  if veres  % drop zero and infinite frequency, as VERES data has neither
    k = 2:numel(vessel.freqs)-1;
    vessel.freqs = vessel.freqs(k);
    vessel.A = vessel.A(:,:,k);
    vessel.B = vessel.B(:,:,k);
    vessel.C = vessel.C(:,:,k);
  end
  here = pwd;
  cd(tempdir());  % vessel2ss saves a MAT-file
  v = vessel2ss(vessel);
  cd(here);
  out = struct('MA', v.MA, 'Minv', v.Minv, 'G', v.G, 'r_g', v.r_g);
  out.Ar = v.Ar; out.Br = v.Br; out.Cr = v.Cr; out.Dr = v.Dr;
end
record(outdir, 'vessel2ss_case', 1, ...
       {{'supply.mat', 0, 2.5}, {'supply.mat', 1, 2.5}});

rmpath(fdi_stubs, fullfile(fdi_stubs, '..', 'plots'));
