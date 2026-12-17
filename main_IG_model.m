%%% description 

clc, clear all, close all

%% Setup paths
addpath(genpath('src'));
addpath('Data');

%% 1. Data cleaning & extraction
data = "/Users/baudotedua/Dropbox/Mac/Documents/MATLAB/CompFin/Energy_Project/Data/DATA_FREEX.xlsx";
[forward_curve, volatility_surfaces, discount_factors] = CleanDataset(data);

%%
VolSurfacePlot(volatility_surfaces(1));
VolSurfacePlot(volatility_surfaces(2));

% Esempio di estrazione vettoriale dei discount factor per tutti i tenor della superficie 2026:
df_2026 = GetDiscountFactor(discount_factors, 0, volatility_surfaces(1).tenors);

%% 2. Calibration


params = CalibrationEngine(forward_curve, volatility_surfaces, discount_factors, false, false);


% some plots on the obtained distributions of IG and sinusoidal function

%% Troubleshooting
params_prova.Y0    = 1;
params_prova.beta  = [11.167871, 0.685366];
params_prova.eta   = [162.088420, 0.000100];
params_prova.A     = 390.243849;
params_prova.B     = 390.243849;
params_prova.C     = 0.000000;
params_prova.kappa = [1, 1]; % Opzionale per SwapPricing, utile se lo passi a CallPricing

swap_prices = SwapPricing(0, [], 1, 2, params_prova);
fprintf('Swap price (T1=1, T2=2): %.4f EUR/MWh\n', swap_prices);

swaps_all  = forward_curve.all;

%%
%% Plot della Forward / Swap Curve (Solo Monthly e Quarterly)
figure('Color', 'w', 'Position', [100, 100, 950, 500]);
hold on; grid on; box on;

% Colori distinti
c_m = [0.00, 0.45, 0.74]; % Blu     - Monthly (1M)
c_q = [0.85, 0.33, 0.10]; % Arancio - Quarterly (3M)

% --- 1. Monthly (1M) ---
s = forward_curve.monthly;
for i = 1:numel(s.price)
    h1 = plot([s.T1(i), s.T2(i)], [s.price(i), s.price(i)], ...
              'Color', c_m, 'LineWidth', 2.4);
end
scatter(0.5*(s.T1 + s.T2), s.price, 40, c_m, 'filled', 'HandleVisibility', 'off');

% --- 2. Quarterly (3M) ---
s = forward_curve.quarterly;
for i = 1:numel(s.price)
    h2 = plot([s.T1(i), s.T2(i)], [s.price(i), s.price(i)], ...
              'Color', c_q, 'LineWidth', 2.4);
end
scatter(0.5*(s.T1 + s.T2), s.price, 40, c_q, 'filled', 'HandleVisibility', 'off');

% Formatting
xlabel('Delivery Period [years from t_0]', 'FontSize', 11);
ylabel('Swap Price [EUR/MWh]', 'FontSize', 11);
title('French Power Swap Curve: Monthly vs. Quarterly', 'FontSize', 13, 'FontWeight', 'bold');
legend([h1, h2], {'Monthly (1M)', 'Quarterly (3M)'}, 'Location', 'northeast', 'FontSize', 10);

hold off;