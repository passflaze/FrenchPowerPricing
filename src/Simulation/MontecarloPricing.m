function [prices, std_err] = MontecarloPricing(Texp, T1, T2, strikes, type, params, Nsim, Ntrunc, discount_factor)
%MONTECARLOPRICING Prices European call or put options on a swap via Monte Carlo.
%
%   Simulates Nsim independent realizations of F(Texp, T1, T2) using
%   SimulationEngine and computes discounted option prices and Monte Carlo
%   standard errors across all requested strikes.
%
%   Inputs:
%       Texp            - Option expiration time [years]
%       T1              - Delivery period start time [years]
%       T2              - Delivery period end time [years]
%       strikes         - Vector of strike prices [EUR/MWh]
%       type            - Option type: 'call' or 'put' (case-insensitive)
%       params          - Struct of calibrated model parameters
%       Nsim            - Number of Monte Carlo simulations
%       Ntrunc          - Truncation level for the Marcus-Rosinski series
%       discount_factor - Discount factor P(0, Texp)
%
%   Outputs:
%       prices          - Row vector (1 x K) of discounted option prices
%       std_err         - Row vector (1 x K) of Monte Carlo standard errors

    %% 1. Validate option type
    if strcmpi(type, 'call')
        ind = 1;
    elseif strcmpi(type, 'put')
        ind = -1;
    else
        error('MontecarloPricing:InvalidType', ...
              'Option type must be ''call'' or ''put''.');
    end

    %% 2. Simulate independent swap prices at Texp
    rng(0); % Set seed ONCE before the loop for reproducible, independent draws
    swap_prices = zeros(Nsim, 1);
    tic;
    for i = 1:Nsim
        swap_prices(i) = SimulationEngine(params, Texp, T1, T2, Ntrunc);
    
        if mod(i, 1000) == 0
            elapsed = toc;
            eta = elapsed * (Nsim - i) / i;
            fprintf('Simulation %d / %d (%.1f%%) | Elapsed: %.1f s | ETA: %.1f s\n', ...
                    i, Nsim, 100 * i / Nsim, elapsed, eta);
        end
    end

    %% 3. Vectorized payoff computation across all strikes
    K       = strikes(:)'; % Force row vector (1 x K) for implicit expansion
    payoffs = max(ind * (swap_prices - K), 0); % Nsim x K

    prices  = discount_factor * mean(payoffs, 1);
    std_err = discount_factor * std(payoffs, 0, 1) / sqrt(Nsim);

end