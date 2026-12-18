function [swap_value] = SimulationEngine(params, Texp, T1, T2, N, seed)
%SIMULATIONENGINE Simulates one realization of the swap price F(Texp, T1, T2)
%   for the two-factor arithmetic IG-OU electricity model.
%
%   Under the risk-neutral measure Q (with zero market price of risk and
%   unit-mean, variance-kappa_j IG subordinators I_j), the swap price fixed
%   at option expiry Texp for the delivery period [T1, T2] is:
%       F(Texp, T1, T2) = Cdet + c1 * Y_1(Texp) + c2 * Y_2(Texp)
%
%   Each factor Y_j(Texp) is simulated in a single exact step from t0 = 0
%   (delta = Texp) via the Marcus-Rosinski series representation truncated
%   at N terms:
%       Y_j(delta) = exp(-beta_j * delta) * (Y0_j + eta_j * Z_j)
%       Z_j       ~= sum_{i=1}^N l_j^{-1}(a_{j,i} / delta) * exp(beta_j * u_{j,i} * delta)
%   where u_{j,i} ~ U(0,1) are normalized jump times, a_{j,i} are unit-rate
%   Poisson arrival times (cumulative sums of i.i.d. Exp(1) increments), and
%   l_j^{-1} is the inverse of the IG upper tail integral JumpMeasure(x, kappa_j).
%
%   Inputs:
%       params - Struct with calibrated fields:
%                  .A, .B, .C  : seasonal parameters (Lambda(t) = A*sin(2*pi*t) + B + C*t)
%                  .beta       : 1x2 vector [beta1, beta2] of mean-reversion speeds
%                  .eta        : 1x2 vector [eta1, eta2] of jump scaling parameters
%                  .kappa      : scalar or 1x2 vector [kappa1, kappa2] of IG variances
%                  .Y0         : scalar or 1x2 vector [Y0_1, Y0_2] of initial factor values
%       Texp   - Option expiration time [years] (delta = Texp - t0, with t0 = 0)
%       T1     - Delivery period start time [years] (T1 >= Texp)
%       T2     - Delivery period end time [years] (T2 > T1)
%       N      - Truncation level for the Marcus-Rosinski jump series
%       seed   - (Optional) RNG seed; pass [] or omit to keep current RNG state
%
%   Output:
%       swap_value - Simulated swap price F(Texp, T1, T2) [EUR/MWh]

    %% 1. Deterministic part and affine loading coefficients
    t0    = 0;
    delta = Texp - t0;

    A     = params.A;
    B     = params.B;
    C     = params.C;
    beta1 = params.beta(1);
    beta2 = params.beta(2);
    eta1  = params.eta(1);
    eta2  = params.eta(2);

    if isscalar(params.kappa)
        kappa1 = params.kappa;
        kappa2 = params.kappa;
    else
        kappa1 = params.kappa(1);
        kappa2 = params.kappa(2);
    end

    if isscalar(params.Y0)
        Y0_1 = params.Y0;
        Y0_2 = params.Y0;
    else
        Y0_1 = params.Y0(1);
        Y0_2 = params.Y0(2);
    end

    % Time-averaged seasonal function over [T1, T2]
    tau = T2 - T1;
    lambda_avg = (A / (2 * pi * tau)) * (cos(2 * pi * T1) - cos(2 * pi * T2)) ...
                 + B + 0.5 * C * (T1 + T2);

    % Factor loadings c_j = (1/tau) * int_{T1}^{T2} exp(-beta_j * (u - Texp)) du
    c1 = (exp(-beta1 * (T1 - Texp)) - exp(-beta1 * (T2 - Texp))) / (beta1 * tau);
    c2 = (exp(-beta2 * (T1 - Texp)) - exp(-beta2 * (T2 - Texp))) / (beta2 * tau);

    % Full deterministic intercept including long-run IG-OU mean shifts
    Cdet = lambda_avg ...
           + (eta1 / beta1) * (1 - c1) ...
           + (eta2 / beta2) * (1 - c2);

    if delta == 0
        swap_value = Cdet + c1 * Y0_1 + c2 * Y0_2;
        return;
    end

    %% 2. Simulate the auxiliary random variables
    if nargin >= 6 && ~isempty(seed)
        rng(seed);
    end

    % Normalized jump arrival times u_{j,i} ~ U(0, 1)
    u1 = rand(N, 1);
    u2 = rand(N, 1);

    % Unit-rate Poisson arrival times a_{j,i} = sum_{k=1}^i E_k, with E_k ~ Exp(1)
    a1 = cumsum(max(exprnd(1, N, 1), realmin));
    a2 = cumsum(max(exprnd(1, N, 1), realmin));

    %% 3. Invert JumpMeasure via fzero and put together the formulas
    y1   = a1 ./ delta;
    y2   = a2 ./ delta;
    res1 = zeros(N, 1);
    res2 = zeros(N, 1);

    % Solve JumpMeasure(x, kappa_j) - a_{j,i}/delta = 0 for each jump term i = 1,...,N
    for i = 1:N
        % Factor 1: bracket the root of the strictly decreasing tail integral
        objfun1 = @(x) JumpMeasure(x, kappa1) - y1(i);
        x_lo = 1.0;
        if objfun1(x_lo) < 0
            while objfun1(x_lo) < 0 && x_lo > realmin
                x_hi = x_lo;
                x_lo = x_lo * 0.5;
            end
        else
            x_hi = 2.0 * x_lo;
            while objfun1(x_hi) > 0 && isfinite(x_hi)
                x_lo = x_hi;
                x_hi = x_hi * 2.0;
            end
        end
        res1(i) = fzero(objfun1, [x_lo, x_hi]);

        % Factor 2: bracket the root of the strictly decreasing tail integral
        objfun2 = @(x) JumpMeasure(x, kappa2) - y2(i);
        x_lo = 1.0;
        if objfun2(x_lo) < 0
            while objfun2(x_lo) < 0 && x_lo > realmin
                x_hi = x_lo;
                x_lo = x_lo * 0.5;
            end
        else
            x_hi = 2.0 * x_lo;
            while objfun2(x_hi) > 0 && isfinite(x_hi)
                x_lo = x_hi;
                x_hi = x_hi * 2.0;
            end
        end
        res2(i) = fzero(objfun2, [x_lo, x_hi]);
    end

    % Truncated Marcus-Rosinski sums Z_j ~= sum_{i=1}^N l_j^{-1}(a_{j,i}/delta) * exp(beta_j * u_{j,i} * delta)
    z1 = sum(res1 .* exp(beta1 * u1 * delta));
    z2 = sum(res2 .* exp(beta2 * u2 * delta));

    % Exact OU transitions from t0 = 0 to Texp
    yterm1 = exp(-beta1 * delta) * Y0_1 + eta1 * exp(-beta1 * delta) * z1;
    yterm2 = exp(-beta2 * delta) * Y0_2 + eta2 * exp(-beta2 * delta) * z2;

    % Assemble the simulated swap price
    swap_value = Cdet + c1 * yterm1 + c2 * yterm2;

end

