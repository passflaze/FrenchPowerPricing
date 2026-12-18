function [params] = CalibrationEngine_STRAT2(forward_curve, volatility_surfaces, discount_factors, weights_fwd, weights_opt)
%CALIBRATIONENGINE Two-step calibration of the two-factor arithmetic IG-OU model.
%
%   Step 1: Calibrates the deterministic seasonal function Lambda_tot(t) = A*sin(2*pi*t) + B_tot + C*t
%           against the French Power swap curve with Y_1, Y_2 turned off (Y0 = 0, eta = 0),
%           giving much higher weight to annual swaps (|A| <= B_tot).
%
%   Step 2: Holding A and C fixed, calibrates the stochastic parameters (beta_1, beta_2, eta_1, eta_2, kappa)
%           against European call prices by centering the IG-OU factors:
%               B_orig = B_tot - (eta_1/beta_1 + eta_2/beta_2)
%           with disjoint bounds for slow (Y_1) and fast/spike (Y_2) factors and |A| <= B_orig.

    t_total = tic;
    t0 = 0; % Valuation time

    fprintf('\n==============================================================\n');
    fprintf('  TWO-STEP CALIBRATION ENGINE: 2-FACTOR ARITHMETIC IG-OU\n');
    fprintf('==============================================================\n');
    fprintf('  Weights Forward Curve : %s (Annual-anchored)\n', string(weights_fwd));
    fprintf('  Weights Options       : %s\n', string(weights_opt));
    fprintf('--------------------------------------------------------------\n\n');

    %% 1. Step 1: Calibration of Seasonal Parameters (A, B_tot, C) anchored on Annual Swaps
    fprintf('[STEP 1] Starting Seasonal Parameters Calibration on Forward / Swap Curve...\n');
    t_step1 = tic;

    swaps_all  = forward_curve.all;
    market_swp = swaps_all.price(:);
    n_swp      = numel(market_swp);
    tau_swp    = swaps_all.T2(:) - swaps_all.T1(:);
    T_max      = max(swaps_all.T2(:));

    % Assign weights by contract maturity length:
    %   Annual swaps (tau > 0.8 y)         -> high weight to anchor long-term mean
    %   Quarterly swaps (0.2 < tau <= 0.8) -> medium weight to identify seasonal amplitude A
    %   Monthly swaps (tau <= 0.2 y)       -> low weight (short-end spikes left to Y_1, Y_2)
    is_annual    = tau_swp > 0.8;
    is_quarterly = (tau_swp > 0.2) & (tau_swp <= 0.8);
    is_monthly   = tau_swp <= 0.2;

    w_swp = zeros(n_swp, 1);
    w_swp(is_annual)    = 1.0;
    w_swp(is_quarterly) = 2.0;
    w_swp(is_monthly)   = 20.0;
    w_swp = w_swp / mean(w_swp);

    fprintf('         Loaded %d swap contracts (%d monthly, %d quarterly, %d annual).\n', ...
            n_swp, sum(is_monthly), sum(is_quarterly), sum(is_annual));

    % Parameter vector: s = [A, B_tot, C]
    % Constraint: |A| <= B_tot
    s0   = [ 50.0, 200.0,  -5.0];
    lb_s = [-1000,   0.0, -100.0];
    ub_s = [ 1000,  3000, 100.0];

    A_s = [ 1, -1, 0;
           -1, -1, 0];
    b_s = [0; 0];

    % Stochastic factors completely turned off (Y0 = 0, eta = [0, 0])
    obj_fwd = @(s) sum(w_swp .* ( ...
        SwapPricing(t0, swaps_all.T_exp, swaps_all.T1, swaps_all.T2, ...
            struct('Y0', 0, 'beta', [1.0, 10.0], 'eta', [0.0, 0.0], ...
                   'A', s(1), 'B', s(2), 'C', s(3), 'kappa', [1, 1])) - market_swp ).^2);

    opts_fwd = optimoptions('fmincon', ...
        'Algorithm', 'sqp', ...
        'Display', 'iter', ...
        'FunctionTolerance', 1e-10, ...
        'StepTolerance', 1e-10, ...
        'MaxIterations', 1000, ...
        'MaxFunctionEvaluations', 10000);

    [s_sol, fval_fwd, exitflag_fwd] = fmincon(obj_fwd, s0, A_s, b_s, [], [], lb_s, ub_s, [], opts_fwd);

    A_sol = s_sol(1);
    B_tot = s_sol(2);
    C_sol = s_sol(3);
    margin_pos = B_tot - abs(A_sol);

    swp_model = SwapPricing(t0, swaps_all.T_exp, swaps_all.T1, swaps_all.T2, ...
        struct('Y0', 0, 'beta', [1.0, 10.0], 'eta', [0.0, 0.0], ...
               'A', A_sol, 'B', B_tot, 'C', C_sol, 'kappa', [1, 1]));
    rmse_fwd        = sqrt(mean((swp_model - market_swp).^2));
    rmse_fwd_annual = sqrt(mean((swp_model(is_annual) - market_swp(is_annual)).^2));
    dt_step1        = toc(t_step1);

    fprintf('\n[STEP 1] Completed in %.2f s (exitflag = %d)\n', dt_step1, exitflag_fwd);
    fprintf('         Calibrated seasonal params:\n');
    fprintf('           A     = %.6f, B_tot = %.6f, C = %.6f  (B_tot - |A| = %.6f)\n', ...
            A_sol, B_tot, C_sol, margin_pos);
    fprintf('         Weighted SSE = %.6e | Overall RMSE = %.4f | Annual RMSE = %.4f EUR/MWh\n', ...
            fval_fwd, rmse_fwd, rmse_fwd_annual);
    fprintf('--------------------------------------------------------------\n\n');

    %% 2. Step 2: Calibration of Stochastic Parameters (Y_1 slow, Y_2 fast) on Volatility Surfaces
    fprintf('[STEP 2] Starting Stochastic Parameters Calibration on Volatility Surfaces...\n');
    t_step2 = tic;

    n_surf       = numel(volatility_surfaces);
    market_calls = cell(1, n_surf);
    w_calls      = cell(1, n_surf);
    total_opts   = 0;

    for s = 1:n_surf
        surf_s = volatility_surfaces(s);
        market_calls{s} = RetrieveCallPrices(surf_s, discount_factors, forward_curve.annual);

        [n_tenors, n_strikes] = size(market_calls{s});
        total_opts = total_opts + n_tenors * n_strikes;

        if weights_opt
            K_mat = repmat(surf_s.strikes, n_tenors, 1);
            rel_moneyness = (K_mat - surf_s.F_mkt) / surf_s.F_mkt;
            w_s = exp(-2.0 * (rel_moneyness .^ 2));
            w_calls{s} = w_s / mean(w_s(:));
        else
            w_calls{s} = ones(n_tenors, n_strikes);
        end
        fprintf('         Surface %d (%s): %d tenors x %d strikes = %d call quotes.\n', ...
                s, string(surf_s.year), n_tenors, n_strikes, n_tenors * n_strikes);
    end
    fprintf('         Total option quotes loaded: %d\n', total_opts);

    % Parameter vector: x = [beta1 (slow), beta2 (fast/spike), eta1, eta2, kappa]
    % Disjoint bounds enforce beta1 < beta2:
    %   Y_1 (slow / base)  : beta1 in [0.05,  2.0]
    %   Y_2 (fast / spikes): beta2 in [5.00, 30.0]
    x0_opt = [ 0.5, 10.0,   5.0,  20.0,  1.0];
    lb_opt = [0.05,  5.0,  1e-3,  1e-3, 0.01];
    ub_opt = [ 2.0, 30.0, 500.0, 500.0, 20.0];

    % Nonlinear inequality constraint: (eta1/beta1 + eta2/beta2) <= B_tot - |A|
    nonlcon_opt = @(x) deal((x(3) / x(1) + x(4) / x(2)) - margin_pos, []);

    % Objective with centered IG-OU mean: B_eff = B_tot - (eta1/beta1 + eta2/beta2)
    obj_opt = @(x) sum(arrayfun(@(s) ...
        sum(arrayfun(@(i) ...
            sum(w_calls{s}(i, :) .* (reshape(CallPricing(volatility_surfaces(s).strikes, t0, ...
                volatility_surfaces(s).tenors(i), volatility_surfaces(s).T1, volatility_surfaces(s).T2, ...
                volatility_surfaces(s).df(i), volatility_surfaces(s).F_mkt, ...
                struct('Y0', 1, 'beta', [x(1), x(2)], 'eta', [x(3), x(4)], ...
                       'A', A_sol, 'B', B_tot - (x(3)/x(1) + x(4)/x(2)), 'C', C_sol, ...
                       'kappa', [x(5), x(5)]), [], [], 11), 1, []) ...
                - market_calls{s}(i, :)).^2), ...
            1:numel(volatility_surfaces(s).tenors))), ...
        1:n_surf));

    opts_opt = optimoptions('fmincon', ...
        'Algorithm', 'sqp', ...
        'ScaleProblem', true, ...
        'FiniteDifferenceStepSize', 1e-3, ...
        'Display', 'iter', ...
        'FunctionTolerance', 1e-5, ...
        'StepTolerance', 1e-5, ...
        'MaxIterations', 80, ...
        'MaxFunctionEvaluations', 800);

    [x_sol, fval_opt, exitflag_opt] = fmincon(obj_opt, x0_opt, [], [], [], [], ...
                                              lb_opt, ub_opt, nonlcon_opt, opts_opt);

    % Populate final calibrated params struct (with original B_orig = B_tot - mean_IG)
    params.Y0    = 1;
    params.beta  = [x_sol(1), x_sol(2)];
    params.eta   = [x_sol(3), x_sol(4)];
    params.kappa = [x_sol(5), x_sol(5)];
    params.A     = A_sol;
    params.B     = B_tot - (params.eta(1) / params.beta(1) + params.eta(2) / params.beta(2));
    params.C     = C_sol;

    % Step 2 diagnostics (unweighted RMSE across all options with M = 14)
    sq_err_sum = 0;
    for s = 1:n_surf
        surf_s = volatility_surfaces(s);
        for i = 1:numel(surf_s.tenors)
            c_mod = CallPricing(surf_s.strikes, t0, surf_s.tenors(i), surf_s.T1, surf_s.T2, ...
                                surf_s.df(i), surf_s.F_mkt, params, [], [], 14);
            sq_err_sum = sq_err_sum + sum((reshape(c_mod, 1, []) - market_calls{s}(i, :)).^2);
        end
    end
    rmse_opt = sqrt(sq_err_sum / total_opts);
    dt_step2 = toc(t_step2);

    fprintf('\n[STEP 2] Completed in %.2f s (exitflag = %d)\n', dt_step2, exitflag_opt);
    fprintf('         Calibrated stochastic params:\n');
    fprintf('           beta  = [%.6f (slow), %.6f (fast)]\n', params.beta(1), params.beta(2));
    fprintf('           eta   = [%.6f, %.6f]\n', params.eta(1), params.eta(2));
    fprintf('           kappa = [%.6f, %.6f]\n', params.kappa(1), params.kappa(2));
    fprintf('           B_orig = %.6f  (|A| <= B_orig: %s)\n', params.B, string(abs(params.A) <= params.B + 1e-6));
    fprintf('         Weighted SSE = %.6e | Unweighted RMSE = %.4f EUR/MWh\n', fval_opt, rmse_opt);
    fprintf('==============================================================\n');
    fprintf('  TOTAL CALIBRATION TIME: %.2f s\n', toc(t_total));
    fprintf('==============================================================\n\n');

    %% 3. Plot of the Deterministic Seasonal Function Lambda(t)
    t_grid      = linspace(0, T_max, 500);
    Lambda_tot  = A_sol * sin(2 * pi * t_grid) + B_tot    + C_sol * t_grid;
    Lambda_orig = params.A * sin(2 * pi * t_grid) + params.B + params.C * t_grid;
    t_mid_swp   = 0.5 * (swaps_all.T1(:) + swaps_all.T2(:));

    figure('Name', 'Deterministic Seasonal Function', 'Color', 'w');
    hold on; grid on;
    plot(t_grid, Lambda_tot,  'b-',  'LineWidth', 1.8, 'DisplayName', '\Lambda_{tot}(t)  [Step 1 Fit]');
    plot(t_grid, Lambda_orig, 'r--', 'LineWidth', 1.8, 'DisplayName', '\Lambda_{orig}(t) [Seasonal Floor]');
    scatter(t_mid_swp(~is_annual), market_swp(~is_annual), 35, 'k', 'filled', 'DisplayName', 'Monthly / Quarterly Swaps');
    scatter(t_mid_swp(is_annual),  market_swp(is_annual),  70, [0 0.6 0.2], 'd', 'filled', 'DisplayName', 'Annual Swaps (High Weight)');
    yline(0, 'k:', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    xlabel('Time t [years]');
    ylabel('Price [EUR/MWh]');
    title('Calibrated Deterministic Seasonal Function \Lambda(t) — Annual-Anchored');
    legend('Location', 'best');
    hold off;

end