function [discount_factor] = GetDiscountFactor(discount_factors, t0, Tfinal)
%GETDISCOUNTFACTOR Calcola i discount factor P(t0, Tfinal) interpolando sui zero rates
%   Input:
%       discount_factors - struct restituita da CleanDataset
%       t0               - tempo iniziale (datetime oppure scalare in anni; default 0)
%       Tfinal           - vettore (o matrice) di scadenze (in anni da t0, oppure datetime)
%   Output:
%       discount_factor  - vettore/matrice dei discount factor P(t0, Tfinal)

    day_count = 365;

    % Converte t0 in anni rispetto alla valuation date del dataset
    if isdatetime(t0)
        tau0 = days(t0 - discount_factors.t0) / day_count;
    else
        tau0 = double(t0);
    end

    % Converte Tfinal in anni rispetto alla valuation date del dataset
    if isdatetime(Tfinal)
        tau_final = days(Tfinal - discount_factors.t0) / day_count;
    else
        tau_final = tau0 + double(Tfinal);
    end

    % Interpolazione lineare sulla curva dei zero rates continui (flat extrapolation ai bordi)
    r_0 = interp1(discount_factors.T, discount_factors.zero_rates, tau0, 'linear', 'extrap');
    r_final = interp1(discount_factors.T, discount_factors.zero_rates, tau_final, 'linear', 'extrap');

    % Calcolo P(t0, Tfinal) = P(0, Tfinal) / P(0, t0)
    P_0_Tfinal = exp(-r_final .* tau_final);
    P_0_t0 = exp(-r_0 * tau0);

    discount_factor = P_0_Tfinal ./ P_0_t0;
end