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

params = struct();
params = CalibrationEngine(forward_curve, volatility_surfaces, discount_factors, weights_fwd, weights_opt);
% params.eta (vector) params.beta (vector) params.kappa (vector), params.A
% , params.B, params.C (seasonal component)

% some plots on the obtained distributions of IG and sinusoidal function