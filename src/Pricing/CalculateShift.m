function [alpha] = CalculateShift(c, params)
%CALCULATESHIFT Computes the Carr-Madan exponential damping parameter alpha.
%
%   Determines a valid damping shift alpha inside the strip of analyticity of the
%   two-factor IG-OU characteristic function. For each factor j in {1, 2}, the
%   square-root branch point occurs at:
%       alpha_max_j = 1 / (2 * c_j * eta_j * kappa_j)
%   Setting alpha = 0.5 * min_j(alpha_max_j) places the contour at the midpoint of
%   the admissible strip (0, min_j(alpha_max_j)).
%
%   Inputs:
%       c      - 1x2 vector of swap factor weights [c_1, c_2] (or scalar expanded to [c, c])
%       params - Model parameter struct (.eta, .kappa)
%
%   Output:
%       alpha  - Positive scalar damping parameter inside the strip of analyticity

    % Extract 1x2 parameter vectors
    eta   = params.eta(:)';
    kappa = params.kappa(:)';

    if isscalar(c)
        c = [c, c];
    else
        c = c(:)';
    end

    % Upper boundary of the strip of analyticity for each OU factor: 1 / (2 * c_j * eta_j * kappa_j)
    alpha_max = 1 ./ (2 * c .* eta .* kappa);

    % Select midpoint of the admissible strip: 0.5 * min(alpha_max)
    alpha = 0.5 * min(alpha_max);

end