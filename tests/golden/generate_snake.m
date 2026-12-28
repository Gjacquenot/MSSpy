% Reference data for the Eelume model. Run by generate.m.
1;  % marks this file as a script, not a function

% the model structure holds function handles, so it is rebuilt here
function [xdot, uApplied] = eelume_case(x, u, varargin)
  [xdot, uApplied] = eelume(x, u, eelume(), varargin{:});
end
function [M, G, b, axes] = eelume_model()
  kc = eelume();
  M = cat(1, kc.M{:});
  G = cat(1, kc.G{:});
  b = kc.b;
  axes = kc.jointAxis;
end
% drag of one link, through the handle stored in the model
function d = eelume_drag(link, nu)
  kc = eelume();
  d = kc.d{link}(nu);
end
function [B, pos, rot] = eelume_geometry(pos_b, quat_b, theta)
  kc = eelume();
  B = eelumeThrusterMatrix(theta, kc);
  [pos, rot] = eelumeLinkPoses(pos_b, quat_b, theta, kc);
  rot = cat(1, rot{:});
end

nu = [0.4; -0.2; 0.1; 0.15; -0.1; 0.2];
theta_dot = [0.1; -0.2; 0.3; -0.1; 0.05; 0.2; -0.3; 0.1];
theta = [0.5; -0.4; 0.3; 0.2; -0.6; 0.1; 0.7; -0.2];
quat = [0.9; 0.1; -0.2; 0.3]; quat = quat / norm(quat);
pos = [1; -2; 3];
x = [nu; theta_dot; pos; quat; theta];
x0 = [zeros(14,1); zeros(3,1); 1; zeros(11,1)];
tau = [5; -3; 2; 1; -4; 6; -2; 3];
thrust = [10; -8; 5; 3; 20; 15; -6; 4; 7; -9; 2; -1];
u = [tau; thrust];

record(outdir, 'eelume_case', 2, ...
       {{x, u}, {x, u, 0.3, 2.9}, {x, u, 0.5, -1.0, 0.2}, {x0, zeros(20,1)}, ...
        {x, 10 * u, 0.3, 2.9}});  % the last one saturates the inputs
record(outdir, 'eelume_model', 4, {{}});
record(outdir, 'eelume_drag', 1, ...
       {{1, nu}, {5, -2 * nu}, {9, [0; 0; 0; 0; 0.4; -0.3]}, {3, zeros(6,1)}});
record(outdir, 'eelume_geometry', 3, ...
       {{pos, quat, theta}, {zeros(3,1), [1; 0; 0; 0], zeros(8,1)}});

% the closed loop, for the first half second
function varargout = sim_case(T_final)
  data = SIMeelume(T_final, false, false);
  varargout = {data.state, data.positionReference, data.quaternionReference, ...
      data.jointReference, data.integralError, data.appliedInput, ...
      data.hysteresisMode, data.time};
end
record(outdir, 'sim_case', 8, {{0.5}});
