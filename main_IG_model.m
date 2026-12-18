%% ========================================================================
%  MAIN SCRIPT — Two-Factor Arithmetic IG-OU Electricity Market Model
%  ------------------------------------------------------------------------
%  Structure:
%    Part 0: Setup, paths, configuration, and execution flags
%    Part 1: Core exercises (data, calibration, MC pricing, FFT validation)
%    Part 2: Market data and results plots
%    Part 3: Sanity checks and manual troubleshooting scratchpad
% =========================================================================

%% 0. Setup & Configuration
clc;
clear; % Use 'clear' instead of 'clear all' to preserve compiled code caches
close all;

% Add source code and data folders to the MATLAB path
addpath(genpath('src'));
addpath('Data');

% Input dataset path
data_path = "/Users/baudotedua/Dropbox/Mac/Documents/MATLAB/CompFin/Energy_Project/Data/DATA_FREEX.xlsx";

% Execution flags (toggle sections on/off when running the full script)
run_market_plots    = true;   % Sections 2.1 - 2.2
run_result_plots    = true;   % Sections 2.3 - 2.4
run_sanity_checks   = true;   % Sections 3.1 - 3.2
run_troubleshooting = false;  % Section  3.3

% Model calibration flags passed to CalibrationEngine_STRAT2
calib_flag_1 = false;
calib_flag_2 = true;

% Monte Carlo & FFT validation settings (2028-2030 swap put option)
t0_date   = datetime(2025, 11, 4);
Texp_date = datetime(2027, 11, 4);
T1_date   = datetime(2028, 1, 1);
T2_date   = datetime(2028, 12, 31);

strikes           = 200:10:300;
opt_type          = 'put';  % Avoid naming this 'type' (built-in MATLAB command)
Nsim              = 1e5;    % Number of Monte Carlo trajectories
Ntrunc            = 10;     % Marcus-Rosinski jump series truncation level
fft_M             = 14;     % FFT discretization exponent (N_fft = 2^fft_M)
rel_err_min_price = 0.05;   % Minimum FFT price threshold for MRAE [EUR/MWh]


%% ========================================================================
%  PART 1: CORE PIPELINE & EXERCISE EXECUTION
% =========================================================================

%% 1.1 Data Cleaning & Extraction
[forward_curve, volatility_surfaces, discount_factors] = CleanDataset(data_path);

%% 1.2 Two-Step Model Calibration
params = CalibrationEngine_STRAT2(forward_curve, volatility_surfaces, ...
                                  discount_factors, calib_flag_1, calib_flag_2);

%% 1.3 Monte Carlo Simulation (European Options on Swap)
% Convert calendar dates to year fractions under the ACT/365 convention
t0   = 0;
Texp = 2;
T1   = days(T1_date   - t0_date) / 365;
T2   = days(T2_date   - t0_date) / 365;

discount_factor = GetDiscountFactor(discount_factors, t0, Texp);

tic;
[mc_prices, mc_std_err] = MontecarloPricing(Texp, T1, T2, strikes, opt_type, ...
                                            params, Nsim, Ntrunc, discount_factor);
elapsed_mc = toc;

% Standardize outputs as column vectors for tables and downstream plots
K          = strikes(:);
mc_prices  = mc_prices(:);
mc_std_err = mc_std_err(:);
ci95_low   = mc_prices - 1.96 * mc_std_err;
ci95_high  = mc_prices + 1.96 * mc_std_err;

fprintf('\n====================================================================\n');
fprintf('  MONTE CARLO %s PRICES (Nsim = %d, Ntrunc = %d) | Time: %.2f s\n', ...
        upper(opt_type), Nsim, Ntrunc, elapsed_mc);
fprintf('  t0 = %s | Texp = %.4fy | Delivery = [%.4fy, %.4fy] | DF = %.6f\n', ...
        char(t0_date, 'dd-MM-yyyy'), Texp, T1, T2, discount_factor);
fprintf('====================================================================\n');

results_tbl = table(K, mc_prices, mc_std_err, ci95_low, ci95_high, ...
    'VariableNames', {'Strike', 'Price', 'StdErr', 'CI95_Low', 'CI95_High'});
disp(results_tbl);

%% 1.4 Cross-Validation: Monte Carlo vs. Semi-Analytical FFT Pricing
% Compute model-consistent forward price F(0, T1, T2) under Q
F0_mod = SwapPricing(t0, Texp, T1, T2, params);

[fft_calls, z_star] = CallPricing(strikes, t0, Texp, T1, T2, discount_factor, ...
                                  F0_mod, params, [], [], fft_M, [], [], true);
fft_calls = fft_calls(:);

% Convert FFT call prices to put prices via put-call parity when pricing puts
if strcmpi(opt_type, 'put')
    fft_prices = fft_calls - discount_factor * (F0_mod - K);
    fft_label  = 'FFT PUT (Put-Call Parity)';
else
    fft_prices = fft_calls;
    fft_label  = 'FFT CALL';
end

% Compute pricing discrepancies and sampling-band diagnostics
diff_mc_fft = mc_prices - fft_prices;
abs_err     = abs(diff_mc_fft);

% Restrict relative errors to active strikes to avoid FFT noise (~1e-5) below the floor
rel_err_pct          = NaN(size(K));
mask_active          = fft_prices > rel_err_min_price;
rel_err_pct(mask_active) = 100 * abs_err(mask_active) ./ fft_prices(mask_active);

z_score          = NaN(size(K));
mask_se          = mc_std_err > 0;
z_score(mask_se) = diff_mc_fft(mask_se) ./ mc_std_err(mask_se);

in_ci95 = (fft_prices >= ci95_low) & (fft_prices <= ci95_high);

fprintf('\n================================================================================\n');
fprintf('  MONTE CARLO vs FFT %s COMPARISON | F0_mod = %.4f EUR/MWh\n', ...
        upper(opt_type), F0_mod);
fprintf('================================================================================\n');

comp_tbl = table(K, mc_prices, fft_prices, diff_mc_fft, abs_err, rel_err_pct, ...
                 mc_std_err, z_score, in_ci95, ...
    'VariableNames', {'Strike', 'MC_Price', 'FFT_Price', 'MC_minus_FFT', ...
                      'AbsErr', 'RelErr_pct', 'MC_StdErr', 'Z_Score', 'In_CI95'});
disp(comp_tbl);

rmse_val = sqrt(mean(diff_mc_fft.^2));
mae_val  = mean(abs_err);
max_err  = max(abs_err);
if any(mask_active)
    mrae_pct = mean(rel_err_pct(mask_active));
else
    mrae_pct = NaN;
end

fprintf('  RMSE = %.5f | MAE = %.5f | MaxAbsErr = %.5f EUR/MWh | MRAE (FFT > %.2f) = %.3f%%\n', ...
        rmse_val, mae_val, max_err, rel_err_min_price, mrae_pct);
fprintf('  FFT inside MC 95%% CI: %d / %d strikes\n', sum(in_ci95), numel(K));


%% ========================================================================
%  PART 2: PLOTS & VISUALIZATION
% =========================================================================

%% 2.1 Market Plot: Implied Volatility Surfaces
if run_market_plots
    VolSurfacePlot(volatility_surfaces(1));
    VolSurfacePlot(volatility_surfaces(2));
end

%% 2.2 Market Plot: Forward / Swap Curve (Monthly vs. Quarterly)
if run_market_plots
    figure('Name', 'Swap Curve: Monthly vs Quarterly', 'Color', 'w', ...
           'Position', [100, 100, 950, 500]);
    hold on; grid on; box on;

    c_m = [0.00, 0.45, 0.74]; % Blue   - Monthly (1M)
    c_q = [0.85, 0.33, 0.10]; % Orange - Quarterly (3M)

    % Monthly (1M) delivery segments
    s_m = forward_curve.monthly;
    h1  = gobjects(1);
    for i = 1:numel(s_m.price)
        if i == 1
            h1 = plot([s_m.T1(i), s_m.T2(i)], [s_m.price(i), s_m.price(i)], ...
                      'Color', c_m, 'LineWidth', 2.4);
        else
            plot([s_m.T1(i), s_m.T2(i)], [s_m.price(i), s_m.price(i)], ...
                 'Color', c_m, 'LineWidth', 2.4, 'HandleVisibility', 'off');
        end
    end
    scatter(0.5 * (s_m.T1 + s_m.T2), s_m.price, 40, c_m, 'filled', 'HandleVisibility', 'off');

    % Quarterly (3M) delivery segments
    s_q = forward_curve.quarterly;
    h2  = gobjects(1);
    for i = 1:numel(s_q.price)
        if i == 1
            h2 = plot([s_q.T1(i), s_q.T2(i)], [s_q.price(i), s_q.price(i)], ...
                      'Color', c_q, 'LineWidth', 2.4);
        else
            plot([s_q.T1(i), s_q.T2(i)], [s_q.price(i), s_q.price(i)], ...
                 'Color', c_q, 'LineWidth', 2.4, 'HandleVisibility', 'off');
        end
    end
    scatter(0.5 * (s_q.T1 + s_q.T2), s_q.price, 40, c_q, 'filled', 'HandleVisibility', 'off');

    xlabel('Delivery Period [years from t_0]', 'FontSize', 11);
    ylabel('Swap Price [EUR/MWh]', 'FontSize', 11);
    title('French Power Swap Curve: Monthly vs. Quarterly', 'FontSize', 13, 'FontWeight', 'bold');

    leg_handles = [h1, h2];
    leg_labels  = {'Monthly (1M)', 'Quarterly (3M)'};
    valid_leg   = isgraphics(leg_handles);
    if any(valid_leg)
        legend(leg_handles(valid_leg), leg_labels(valid_leg), ...
               'Location', 'northeast', 'FontSize', 10);
    end
    hold off;
end

%% 2.3 Results Plot: Monte Carlo Option Prices
if run_result_plots
    figure('Name', sprintf('Monte Carlo %s Prices', upper(opt_type)), 'Color', 'w');
    errorbar(K, mc_prices, 1.96 * mc_std_err, 'o-', ...
        'LineWidth', 1.6, 'MarkerSize', 6, 'MarkerFaceColor', [0 0.4470 0.7410], ...
        'CapSize', 8, 'DisplayName', sprintf('MC %s Price \\pm 95%% CI', upper(opt_type)));
    grid on;
    xlabel('Strike K [EUR/MWh]');
    ylabel(sprintf('European %s Price [EUR/MWh]', upper(opt_type)));
    title(sprintf('Monte Carlo European %s Prices (T_{exp} = %.2fy, Delivery %d-%d, N_{sim} = %d, N_{trunc} = %d)', ...
          upper(opt_type), Texp, year(T1_date), year(T2_date), Nsim, Ntrunc));
    legend('Location', 'best');
end

%% 2.4 Results Plot: Monte Carlo vs. FFT Comparison & Residuals
if run_result_plots
    figure('Name', sprintf('MC vs FFT %s Comparison', upper(opt_type)), 'Color', 'w');

    subplot(2, 1, 1);
    errorbar(K, mc_prices, 1.96 * mc_std_err, 'o-', ...
        'LineWidth', 1.4, 'MarkerSize', 6, 'CapSize', 6, ...
        'DisplayName', sprintf('MC %s \\pm 95%% CI', upper(opt_type)));
    hold on;
    plot(K, fft_prices, 's--', 'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', fft_label);
    hold off;
    grid on;
    ylabel(sprintf('%s Price [EUR/MWh]', upper(opt_type)));
    title(sprintf('Monte Carlo vs FFT %s Prices (F_0^{mod} = %.2f, T_{exp} = %.2fy, N_{sim} = %d, N_{trunc} = %d)', ...
          upper(opt_type), F0_mod, Texp, Nsim, Ntrunc));
    legend('Location', 'best');

    subplot(2, 1, 2);
    plot(K, diff_mc_fft, 'ko-', 'LineWidth', 1.4, 'MarkerSize', 5, 'DisplayName', 'MC - FFT');
    hold on;
    plot(K,  1.96 * mc_std_err, 'r--', 'LineWidth', 1.0, 'DisplayName', '\pm 1.96 \cdot StdErr');
    plot(K, -1.96 * mc_std_err, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    yline(0, 'k:', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    hold off;
    grid on;
    xlabel('Strike K [EUR/MWh]');
    ylabel('MC - FFT [EUR/MWh]');
    title('Pricing Residuals (MC - FFT) vs 95% Sampling Band');
    legend('Location', 'best');
end


%% ========================================================================
%  PART 3: SANITY CHECKS & TROUBLESHOOTING
% =========================================================================

%% 3.1 Check: Vectorized Discount Factor Extraction Example
if run_sanity_checks
    % Extract discount factors for all tenors of the first volatility surface (e.g., 2026)
    df_2026 = GetDiscountFactor(discount_factors, 0, volatility_surfaces(1).tenors);
    fprintf('\n--- Discount Factor Check (Surface 1 tenors) ---\n');
    disp(table(volatility_surfaces(1).tenors(:), df_2026(:), ...
         'VariableNames', {'Tenor_y', 'DiscountFactor'}));
end

%% 3.2 Check: Market Call Prices & Static Arbitrage Diagnostics
if run_sanity_checks
    for s = 1:numel(volatility_surfaces)
        surf_s = volatility_surfaces(s);
        C_mkt  = RetrieveCallPrices(surf_s, discount_factors, forward_curve.annual);

        fprintf('\n====================================================================\n');
        fprintf('  MARKET CALL PRICES — Surface %d (%s) | F_mkt = %.2f EUR/MWh\n', ...
                s, string(surf_s.year), surf_s.F_mkt);
        fprintf('====================================================================\n');

        row_names = compose('T=%.2fy', surf_s.tenors(:));
        col_names = compose('K_%d', round(surf_s.strikes(:)));
        T_calls   = array2table(round(C_mkt, 2), ...
                                'RowNames', row_names, 'VariableNames', col_names);
        disp(T_calls);

        % Check absence of NaN/Inf and monotonicity in strike K
        has_nan   = any(isnan(C_mkt(:)) | isinf(C_mkt(:)));
        is_mono_K = all(diff(C_mkt, 1, 2) <= 1e-6, 'all');
        fprintf('  Min = %.2f | Max = %.2f | NaN/Inf = %s | Decreasing in K = %s\n', ...
                min(C_mkt(:)), max(C_mkt(:)), string(has_nan), string(is_mono_K));
    end
end

%% 3.3 Troubleshooting: Manual Swap Pricing Test & Data Inspection
if run_troubleshooting
    params_test.Y0    = 1;
    params_test.beta  = [11.167871, 0.685366];
    params_test.eta   = [162.088420, 0.000100];
    params_test.A     = 390.243849;
    params_test.B     = 390.243849;
    params_test.C     = 0.000000;
    params_test.kappa = [1, 1]; % Optional for SwapPricing, required for CallPricing

    swap_price_test = SwapPricing(0, [], 1, 2, params_test);
    fprintf('\n--- Troubleshooting Test ---\n');
    fprintf('  Swap price (T1=1, T2=2): %.4f EUR/MWh\n', swap_price_test);

    % Expose full swap dataset in workspace for manual inspection
    swaps_all = forward_curve.all;
end

%%

%% Diagnostic: calibrated curve vs market annual swaps & deterministic floor
disp(params);

tau  = T2 - T1;
beta = params.beta;
eta  = params.eta;
if isscalar(params.Y0), Y0 = [params.Y0, params.Y0]; else, Y0 = params.Y0; end

c1 = (exp(-beta(1)*(T1 - Texp)) - exp(-beta(1)*(T2 - Texp))) / (beta(1)*tau);
c2 = (exp(-beta(2)*(T1 - Texp)) - exp(-beta(2)*(T2 - Texp))) / (beta(2)*tau);

stoch_mean = c1 * (eta(1)/beta(1)) * (1 - exp(-beta(1)*Texp)) ...
           + c2 * (eta(2)/beta(2)) * (1 - exp(-beta(2)*Texp));
F_min = F0_mod - stoch_mean;

lambda_avg = (params.A / (2*pi*tau)) * (cos(2*pi*T1) - cos(2*pi*T2)) ...
           + params.B + 0.5*params.C*(T1 + T2);
Cdet = lambda_avg + (eta(1)/beta(1))*(1 - c1) + (eta(2)/beta(2))*(1 - c2);
F_min_engine = Cdet + c1*Y0(1)*exp(-beta(1)*Texp) + c2*Y0(2)*exp(-beta(2)*Texp);

fprintf('F0_mod = %.2f | F_min (SwapPricing) = %.2f | F_min (SimulationEngine) = %.2f | E[stoch] = %.2f\n', ...
        F0_mod, F_min, F_min_engine, stoch_mean);

% Compare model swaps vs market annual contracts
ann = forward_curve.annual;
F_mod_ann = zeros(numel(ann.price), 1);
for i = 1:numel(ann.price)
    F_mod_ann(i) = SwapPricing(0, [], ann.T1(i), ann.T2(i), params);
end
disp(table(string(ann.name(:)), ann.T1(:), ann.T2(:), ann.price(:), F_mod_ann, ...
           F_mod_ann - ann.price(:), ...
           'VariableNames', {'Contract', 'T1', 'T2', 'F_mkt', 'F_mod', 'Diff'}));

% Verify non-zero FFT put prices right above F_min
K_test = round(F_min, -1) + (0:10:40);
C_test = CallPricing(K_test, 0, Texp, T1, T2, discount_factor, F0_mod, params, [], [], 14, [], [], true);
P_test = C_test(:) - discount_factor * (F0_mod - K_test(:));
disp(table(K_test(:), P_test, 'VariableNames', {'Strike', 'Put_FFT'}));