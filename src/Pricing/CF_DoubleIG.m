function [phi] = CF_DoubleIG(u, t0, T_opt, c, params)
%CF_DOUBLEIG Characteristic function of the weighted two-factor IG-OU process.
%
%   Evaluates the characteristic function, computing the time integral
%   numerically via MATLAB's adaptive Gauss-Kronrod quadrature.
%
%   Inputs:
%       u      - Vector (or array) of Fourier frequencies (can be complex-shifted u - i*alpha)
%       t0     - Scalar valuation time in year fractions (e.g., 0)
%       T_opt  - Scalar option maturity time in year fractions
%       c      - 1x2 vector of factor weights [c_1, c_2] (or scalar expanded to [c, c])
%       params - Model parameter struct (.Y0, .beta, .eta, .kappa)
%
%   Output:
%       phi    - Complex array of characteristic function values matching the size of u

    orig_size = size(u);
    u = u(:);

    beta  = params.beta(:)';
    eta   = params.eta(:)';
    kappa = params.kappa(:)';

    if isscalar(c)
        c = [c, c];
    else
        c = c(:)';
    end

    if isscalar(params.Y0)
        Y0 = [params.Y0, params.Y0];
    else
        Y0 = params.Y0(:)';
    end

    % 1. Scaled frequencies \hat{u}_j = c_j * u  (N x 2 matrix)
    u_hat = u .* c;

    % 2. Adaptive Gauss-Kronrod numerical integration over r in [t0, T_opt] (N x 2)
    integrand = @(r) 1 - sqrt(1 - 2i * (u_hat .* eta .* kappa) .* exp(-beta * (T_opt - r)));
    num_integral = integral(integrand, t0, T_opt, 'ArrayValued', true);

    % 3. Combine initial-state drift and IG Lévy cumulant across both factors
    tau_opt    = T_opt - t0;
    drift_term = 1i * sum(u_hat .* Y0 .* exp(-beta * tau_opt), 2);
    jump_term  = sum(num_integral ./ kappa, 2);

    phi = reshape(exp(drift_term + jump_term), orig_size);

end