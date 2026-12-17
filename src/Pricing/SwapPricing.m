function [prices] = SwapPricing(t0, T_exp, T1, T2, params)
%SWAPPRICING Computes closed-form swap prices under the two-factor arithmetic IG-OU model.
%
%   Implements Proposition 4.14 of Benth et al. (2008) with continuous delivery over [T1, T2]
%   and settlement at the end of the monitoring period, under the Esscher transform with theta = 0.
%
%   Inputs:
%       t0     - Scalar valuation time in year fractions (e.g., 0 for Nov 4, 2025)
%       T_exp  - Vector of contract expiration times (M x 1)
%       T1     - Vector of delivery period start times (M x 1)
%       T2     - Vector of delivery period end times (M x 1)
%       params - Model parameter struct containing:
%                  .Y0   - Initial state value (scalar or 1x2 vector; default 1 for each factor)
%                  .beta - 1x2 vector of mean-reversion rates [beta_1, beta_2]
%                  .eta  - 1x2 vector of jump scaling parameters [eta_1, eta_2]
%                  .A    - Seasonal amplitude parameter
%                  .B    - Seasonal baseline level parameter
%                  .C    - Seasonal linear trend parameter
%
%   Output:
%       prices - Column vector (M x 1) of analytical swap prices F(t0, T1, T2)

    % Ensure column vectors for contract maturities
    T1 = T1(:);
    T2 = T2(:);
    tau = T2 - T1;

    % Extract model parameters (1 x 2 row vectors for broadcasting across M contracts)
    beta = params.beta(:)';
    eta  = params.eta(:)';
    if isscalar(params.Y0)
        Y0 = [params.Y0, params.Y0];
    else
        Y0 = params.Y0(:)';
    end

    % 1. Deterministic seasonal component integrated over [T1, T2]
    seasonal_part = (params.A ./ (2 * pi * tau)) .* (cos(2 * pi * T1) - cos(2 * pi * T2)) ...
                    + params.B + 0.5 * params.C * (T1 + T2);

    % 2. Stochastic two-factor OU expectation (M x 2 matrix via implicit expansion, summed over factors)
    long_run_mean = eta ./ beta;
    decay_diff    = exp(-beta .* (T1 - t0)) - exp(-beta .* (T2 - t0));
    ou_factors    = long_run_mean + ((Y0 - long_run_mean) ./ (beta .* tau)) .* decay_diff;

    % Total analytical swap price
    prices = seasonal_part + sum(ou_factors, 2);
    prices = prices(:);

end
