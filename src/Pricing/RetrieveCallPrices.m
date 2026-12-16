function [price] = RetrieveCallPrices(surface, discount_factors, annual_swaps)
%RETRIEVECALLPRICES Converts market implied volatility surfaces into European call prices via Black-76.
%
%   Extracts the market swap price F_0 = F(t0, T1, T2) matching the underlying calendar year
%   of the volatility surface (2026 or 2028), retrieves the option maturity discount factors
%   P(t0, T_opt), and evaluates the Black-76 formula across the full (tenor x strike) grid.
%
%   Inputs:
%       surface          - Single struct element from volatility_surfaces (.year, .tenors, .strikes, .vols)
%       discount_factors - Struct containing the discount factor curve and continuous zero rates
%       annual_swaps     - Struct forward_curve.annual (.name, .price, .T_exp, .T1, .T2)
%
%   Output:
%       price            - Matrix (M x N) of Black-76 European call prices (M tenors, N strikes)

    % 1. Select the market swap price F(t0, T1, T2) for the corresponding calendar year (2026 or 2028)
    idx_yr = annual_swaps.name == string(surface.year);
    F0 = annual_swaps.price(idx_yr);

    % 2. Extract option maturities (M x 1), strikes (1 x N), and implied volatilities (M x N)
    T_opt = surface.tenors(:);
    K     = surface.strikes(:)';
    sigma = surface.vols;

    % 3. Retrieve discount factors P(t0, T_opt) for each option maturity (M x 1)
    df = GetDiscountFactor(discount_factors, 0, T_opt);

    % 4. Vectorized Black-76 call pricing across the (M x N) grid
    vol_sqrt_T = sigma .* sqrt(T_opt);
    d1 = (log(F0 ./ K) + 0.5 * (sigma .^ 2) .* T_opt) ./ vol_sqrt_T;
    d2 = d1 - vol_sqrt_T;

    price = df .* (F0 .* normcdf(d1) - K .* normcdf(d2));

end