function [params] = CalibrationEngine(forward_curve, volatility_surfaces, discount_factors, weights_fwd, weights_opt)
%CALIBRATIONENGINE Two-step calibration of the two-factor arithmetic IG-OU model.
%
%   Step 1: Calibrates the deterministic seasonal function Lambda(t) = A*sin(2*pi*t) + B + C*t
%           and the Ornstein-Uhlenbeck parameters (beta_1, beta_2, eta_1, eta_2) against the
%           French Power swap curve via constrained non-linear least squares.
%           Note: Under the Esscher transform with theta = 0, the IG variance parameter kappa
%           does not enter the swap pricing formula and is unidentifiable in Step 1.
%
%   Step 2: Holding Step 1 parameters fixed, calibrates the shared Inverse Gaussian variance
%           parameter kappa (kappa_1 = kappa_2 = kappa > 0) against European call prices
%           implied by the 2026 and 2028 volatility surfaces via FFT Fourier pricing.
%
%   Inputs:
%       forward_curve       - Struct with fields .monthly, .quarterly, .annual, .all
%       volatility_surfaces - Struct array containing market implied volatility surfaces
%       discount_factors    - Struct containing discount curve and continuous zero rates
%       weights_fwd         - Boolean flag to enable decaying maturity weights on swaps
%       weights_opt         - Boolean flag to enable radial ATM weights on option prices
%
%   Output:
%       params              - Struct with calibrated fields: .Y0, .beta, .eta, .A, .B, .C, .kappa

    %% 1. Step 1: Calibration on the Forward / Swap Curve (beta1, beta2, eta1, eta2, A, B, C)
    swaps_all  = forward_curve.all;
    market_swp = swaps_all.price;
    n_swp      = numel(market_swp);

    % Weight vector for swap contracts (higher weight on shorter, more liquid maturities)
    if weights_fwd
        w_swp = exp(-0.15 * swaps_all.T_exp);
        w_swp = w_swp / mean(w_swp);
    else
        w_swp = ones(n_swp, 1);
    end

    % Parameter vector: x = [beta1, beta2, eta1, eta2, A, B, C]
    % Analytical admissibility constraints:
    %   1) Mean-reversion speeds: beta1 > beta2 > 0 (breaks factor permutation symmetry)
    %   2) Jump sizes: eta1 > 0, eta2 > 0
    %   3) Non-negative seasonal function Lambda(t) >= 0 for all t >= 0: |A| <= B and C >= 0
    x0 = [8.0,  0.5,  50.0, 20.0, 40.0, 150.0,  5.0];
    lb = [1e-3, 1e-4, 1e-4, 1e-4, -1000,   0.0,  0.0];
    ub = [200,  50.0, 5000, 5000,  1000,  3000,  500];

    % Linear inequality constraints A_ineq * x <= b_ineq:
    %   Row 1: -beta1 + beta2 <= -1e-3  (enforces beta1 > beta2)
    %   Row 2:  A - B <= 0              (enforces A <= B)
    %   Row 3: -A - B <= 0              (enforces -A <= B, i.e., |A| <= B)
    A_ineq = [
        -1,  1, 0, 0,  0,  0, 0;
         0,  0, 0, 0,  1, -1, 0;
         0,  0, 0, 0, -1, -1, 0
    ];
    b_ineq = [-1e-3; 0; 0];

    % Weighted sum of squared errors objective for fmincon
    obj_fwd = @(x) sum(w_swp .* ( ...
        SwapPricing(0, swaps_all.T_exp, swaps_all.T1, swaps_all.T2, ...
            struct('Y0', 1, 'beta', [x(1), x(2)], 'eta', [x(3), x(4)], ...
                   'A', x(5), 'B', x(6), 'C', x(7), 'kappa', [1, 1])) - market_swp ).^2);

    opts_fwd = optimoptions('fmincon', ...
        'Algorithm', 'sqp', ...
        'Display', 'iter', ...
        'FunctionTolerance', 1e-10, ...
        'StepTolerance', 1e-10, ...
        'MaxIterations', 1000, ...
        'MaxFunctionEvaluations', 10000);

    x_sol = fmincon(obj_fwd, x0, A_ineq, b_ineq, [], [], lb, ub, [], opts_fwd);

    % Explicitly populate calibrated Step 1 fields in the output struct
    params.Y0    = 1;
    params.beta  = [x_sol(1), x_sol(2)];
    params.eta   = [x_sol(3), x_sol(4)];
    params.A     = x_sol(5);
    params.B     = x_sol(6);
    params.C     = x_sol(7);
    params.kappa = [1, 1]; % Placeholder; calibrated in Step 2

    %% 2. Step 2: Calibration of the Shared IG Parameter kappa on Volatility Surfaces
    n_surf = numel(volatility_surfaces);
    market_calls = cell(1, n_surf);
    w_calls      = cell(1, n_surf);

    for s = 1:n_surf
        surf_s = volatility_surfaces(s);
        market_calls{s} = RetrieveCallPrices(surf_s, discount_factors, forward_curve.annual);

        [n_tenors, n_strikes] = size(market_calls{s});
        if weights_opt
            % Radial Gaussian weights centered at the ATM forward level for each surface
            F_cal = forward_curve.annual.price(forward_curve.annual.name == string(surf_s.year));
            K_mat = repmat(surf_s.strikes, n_tenors, 1);
            rel_moneyness = (K_mat - F_cal) / F_cal;
            w_s = exp(-2.0 * (rel_moneyness .^ 2));
            w_calls{s} = w_s / mean(w_s(:));
        else
            w_calls{s} = ones(n_tenors, n_strikes);
        end
    end

    % Analytical admissibility constraint on IG variance parameter: kappa > 0
    % (The FFT strip constraint 0 < alpha < 1/(2*c_j*eta_j*kappa) is enforced inside PriceCall)
    kappa_lb = 1e-4;
    kappa_ub = 50.0;

    obj_opt = @(k) sum(cellfun(@(surf_s, mkt_c, w_c) ...
        sum(w_c(:) .* (reshape(PriceCall(surf_s, discount_factors, ...
            struct('Y0', params.Y0, 'beta', params.beta, 'eta', params.eta, ...
                   'A', params.A, 'B', params.B, 'C', params.C, 'kappa', [k, k])), [], 1) - mkt_c(:)).^2), ...
        num2cell(volatility_surfaces), market_calls, w_calls));

    opts_opt = optimset('Display', 'iter', 'TolX', 1e-6);
    kappa_sol = fminbnd(obj_opt, kappa_lb, kappa_ub, opts_opt);

    % Explicitly store calibrated shared IG parameter for both OU factors
    params.kappa = [kappa_sol, kappa_sol];

end