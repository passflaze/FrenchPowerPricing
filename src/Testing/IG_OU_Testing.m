%% test_cf_and_fft.m
% Unit tests for CF_DoubleIG and CallPricing (FFT engine):
%   1) CF normalization phi(0) = 1 and Hermitian symmetry
%   2) Bilateral FFT engine validation against closed-form Bachelier formula
%   3) Call price curve plot under the two-factor arithmetic IG-OU model

clear; clc; close all;

addpath(genpath('src'));

%% 0. Shared test setup & IG-OU parameters
t0    = 0;
T_opt = 0.5;          % Option maturity: 6 months
T1    = 1.0;          % Swap delivery start: 1 year
T2    = 2.0;          % Swap delivery end: 2 years (annual swap)
df    = 0.985;        % Discount factor P(t0, T_opt)

% % Realistic two-factor arithmetic IG-OU parameters
% params.Y0    = 1;
% params.beta  = [5.0, 0.5];     % Fast & slow mean-reversion speeds
% params.eta   = [40.0, 15.0];   % Jump scaling parameters
% params.A     = 20.0;           % Seasonal amplitude
% params.B     = 120.0;          % Seasonal baseline level
% params.C     = 0.0;            % Seasonal linear trend
% params.kappa = [0.5, 0.5];     % IG variance parameter

% Set 1: Alta volatilità dei salti (kappa elevato, più facile da notare subito)
params.Y0    = 1;
params.beta  = [2.0, 0.3];      % mean-reversion più lento rispetto a [5.0, 0.5]
params.eta   = [60.0, 30.0];    % scala dei salti più ampia
params.A     = 20.0;
params.B     = 120.0;
params.C     = 0.0;
params.kappa = [5.0, 5.0];      % varianza IG aumentata di 10x rispetto a [0.5, 0.5]


tau = T2 - T1;
c   = (exp(-params.beta .* (T1 - T_opt)) - exp(-params.beta .* (T2 - T_opt))) ./ (params.beta * tau);
alpha_ig = CalculateShift(c, params);

%% 1. Test CF_DoubleIG: phi(0) = 1 and Hermitian symmetry
fprintf('=====================================================\n');
fprintf('1. CF_DOUBLEIG TESTS\n');
fprintf('=====================================================\n');

% (a) Normalization at u = 0
phi_0 = CF_DoubleIG(0, t0, T_opt, c, params);
err_norm = abs(phi_0 - 1);
fprintf('Normalization  |phi(0) - 1|                    : %.3e\n', err_norm);

% (b) Hermitian symmetry: phi(-u - i*alpha) == conj(phi(u - i*alpha))
u_test = linspace(0.01, 25, 100);
phi_pos = CF_DoubleIG( u_test - 1i * alpha_ig, t0, T_opt, c, params);
phi_neg = CF_DoubleIG(-u_test - 1i * alpha_ig, t0, T_opt, c, params);
err_sym = max(abs(phi_neg - conj(phi_pos)));
fprintf('Hermitian sym  max|phi(-u-ia) - conj(phi(u-ia))|: %.3e\n\n', err_sym);

%% 2. Validate CallPricing (FFT engine) against closed-form Bachelier formula
fprintf('=====================================================\n');
fprintf('2. FFT ENGINE VALIDATION VS BACHELIER\n');
fprintf('=====================================================\n');

% Normal swap price at maturity: F_T ~ N(mu_bach, sigma_T^2)
mu_bach   = 150.0;                  % Forward/swap price F(t0, T1, T2)
sigma_ann = 25.0;                   % Normal annual volatility [EUR/MWh / sqrt(yr)]
sigma_T   = sigma_ann * sqrt(T_opt);
K_bach    = linspace(100, 200, 11); % Test strikes around ATM = 150

% Closed-form Bachelier call prices
d = (mu_bach - K_bach) / sigma_T;
C_bach_exact = df * ((mu_bach - K_bach) .* normcdf(d) + sigma_T * normpdf(d));

% Compute the same constant_term used inside CallPricing so the Normal CF
% models the stochastic part Y_hat = F_T - constant_term ~ N(mu_bach - constant_term, sigma_T^2)
c_tmp = (exp(-params.beta .* (T1 - T_opt)) - exp(-params.beta .* (T2 - T_opt))) ./ (params.beta * tau);
seasonal_int = (params.A / (2 * pi * tau)) * (cos(2 * pi * T1) - cos(2 * pi * T2)) ...
               + params.B + 0.5 * params.C * (T1 + T2);
constant_term = seasonal_int + sum((params.eta ./ params.beta) .* (1 - c_tmp));

cf_norm    = @(u) exp(1i * u * (mu_bach - constant_term) - 0.5 * (sigma_T^2) * (u .^ 2));
alpha_bach = 0.1; % Any alpha > 0 is valid for a Gaussian distribution

% Call the generic CallPricing engine directly with cf_norm and alpha_bach
[C_bach_fft , ~] = CallPricing(K_bach, t0, T_opt, T1, T2, df, mu_bach, params, ...
                              cf_norm, alpha_bach, 13, 0.025, [], true);

% Print comparison table
abs_err_bach = abs(C_bach_fft - C_bach_exact);
fprintf('%8s | %12s | %12s | %12s\n', 'Strike', 'Bachelier', 'FFT', 'Abs Error');
fprintf('-----------------------------------------------------\n');
for i = 1:numel(K_bach)
    fprintf('%8.2f | %12.6f | %12.6f | %12.3e\n', K_bach(i), C_bach_exact(i), C_bach_fft(i), abs_err_bach(i));
end
fprintf('-----------------------------------------------------\n');
fprintf('Max absolute error vs Bachelier: %.3e\n\n', max(abs_err_bach));

% Plot Bachelier exact vs FFT
figure('Name', 'FFT Validation vs Bachelier', 'Color', 'w');
subplot(2, 1, 1);
plot(K_bach, C_bach_exact, 'k-', 'LineWidth', 2, 'DisplayName', 'Bachelier Exact');
hold on;
plot(K_bach, C_bach_fft, 'ro', 'MarkerSize', 6, 'LineWidth', 1.5, 'DisplayName', 'CallPricing (FFT)');
xline(mu_bach, 'b:', 'LineWidth', 1.2, 'DisplayName', sprintf('ATM = %.2f', mu_bach));
hold off;
grid on;
ylabel('Call Price [EUR/MWh]');
title('FFT Engine Validation against Closed-Form Bachelier');
legend('Location', 'northeast');

subplot(2, 1, 2);
semilogy(K_bach, abs_err_bach, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 5);
grid on;
xlabel('Strike K [EUR/MWh]');
ylabel('Absolute Error (log scale)');
title('Absolute Pricing Error |C_{FFT} - C_{Bachelier}|');

%% 3. Plot IG-OU Call Prices over a Strike Grid (using default CF_DoubleIG)
F_ig   = SwapPricing(t0, T_opt, T1, T2, params);
K_grid = linspace(F_ig - 45, F_ig + 45, 61);

alpha = CalculateShift(c, params);

[C_ig_fft , ~] = CallPricing(K_grid, t0, T_opt, T1, T2, df, F_ig, params, [], [], 13, [], [], true);
intrinsic_val = df * max(F_ig - K_grid, 0);

figure('Name', 'Double IG-OU Call Prices (FFT)', 'Color', 'w');
plot(K_grid, C_ig_fft, 'b-', 'LineWidth', 2, 'DisplayName', 'FFT Call Price (Double IG-OU)');
hold on;
plot(K_grid, intrinsic_val, 'k--', 'LineWidth', 1.2, 'DisplayName', 'Discounted Intrinsic Value');
xline(F_ig, 'r:', 'LineWidth', 1.5, 'DisplayName', sprintf('ATM Swap F_0 = %.2f', F_ig));
hold off;

grid on;
xlabel('Strike K [EUR/MWh]', 'FontSize', 11);
ylabel('Call Price [EUR/MWh]', 'FontSize', 11);
title(sprintf('European Call Price under 2-Factor IG-OU (T_{opt}=%.2f, \\kappa=%.2f, \\alpha=%.4f)', ...
      T_opt, params.kappa(1), alpha_ig), 'FontSize', 12);
legend('Location', 'northeast');


