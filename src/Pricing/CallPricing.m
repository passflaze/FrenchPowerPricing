function [price_interpolated , z_star] = CallPricing(K_star, t0, T_opt, T1, T2, df, F_mkt, params, char_func, alpha, M, dz, dx, center_atm)
%CALLPRICING Full Carr-Madan FFT pricing engine for European call options on a power swap.
%
%   Decomposes the arithmetic swap F(T_opt, T1, T2) = C_det + c_1*Y_1(T_opt) + c_2*Y_2(T_opt),
%   maps target strikes K_star to modified strikes z_star = K_star - C_det, computes the
%   bilateral Fourier inversion integral on a centered FFT grid, and interpolates onto z_star.
%
%   Inputs:
%       K_star     - Vector of target market strikes (1 x K or K x 1)
%       t0         - Scalar valuation time in year fractions (e.g., 0)
%       T_opt      - Scalar option maturity time in year fractions
%       T1         - Scalar swap delivery period start time
%       T2         - Scalar swap delivery period end time
%       df         - Scalar discount factor P(t0, T_opt)
%       F_mkt      - Scalar market swap price F(t0, T1, T2) used as the ATM level
%       params     - Model parameter struct (.Y0, .beta, .eta, .A, .B, .C, .kappa)
%       char_func  - (Optional) Function handle phi(u) taking a frequency vector u.
%                    If empty/omitted, defaults to @(u) CF_DoubleIG(u, t0, T_opt, c, params).
%       alpha      - (Optional) Positive damping shift inside the strip of analyticity.
%                    If empty/omitted, defaults to CalculateShift(c, params).
%       M          - (Optional) Grid exponent N = 2^M (default: 14)
%       dz         - (Optional) Modified-strike step size. If both dz and dx are empty/omitted,
%                    defaults to adaptive frequency step dx = alpha / 8.
%       dx         - (Optional) Frequency step size; if provided, overrides dz via dx*dz = 2*pi/N.
%       center_atm - (Optional) Boolean; if true centers z_vec at z_ATM = F_mkt - C_det,
%                    if false centers z_vec at 0 (default: true)
%
%   Outputs:
%       z_star             - Row vector of modified target strikes (K_star - C_det)
%       price_interpolated - Row vector of European call prices at K_star

    %% 0. Handle optional arguments
    if nargin < 9,                         char_func  = [];   end
    if nargin < 10,                        alpha      = [];   end
    if nargin < 11 || isempty(M),          M          = 14;   end
    if nargin < 12,                        dz         = [];   end
    if nargin < 13,                        dx         = [];   end
    if nargin < 14 || isempty(center_atm), center_atm = true; end

    K_star   = K_star(:)';
    tau_swap = T2 - T1;

    beta = params.beta(:)';
    eta  = params.eta(:)';

    %% 1. Swap decomposition F(T_opt, T1, T2) = C_det + c_1*Y_1(T_opt) + c_2*Y_2(T_opt)
    c = (exp(-beta .* (T1 - T_opt)) - exp(-beta .* (T2 - T_opt))) ./ (beta * tau_swap);

    seasonal_int = (params.A / (2 * pi * tau_swap)) * (cos(2 * pi * T1) - cos(2 * pi * T2)) ...
                   + params.B + 0.5 * params.C * (T1 + T2);
    constant_term = seasonal_int + sum((eta ./ beta) .* (1 - c));

    % Modified target strikes: (F - K)+ = (Y_hat - (K - C_det))+
    z_star = K_star - constant_term;

    %% 2. Characteristic function handle and damping shift alpha
    if isempty(char_func)
        char_func = @(u) CF_DoubleIG(u, t0, T_opt, c, params);
    elseif ~isa(char_func, 'function_handle')
        error('CallPricing:InvalidCF', 'char_func must be a valid function handle @(u) ...');
    end

    if isempty(alpha)
        alpha = min(CalculateShift(c, params), 1.0);
    end

    %% 3. Centered FFT grids for frequencies (x_vec) and modified strikes (z_vec)
    N = 2^M;
    if ~isempty(dx)
        delta_x = dx;
        delta_z = (2 * pi) / (N * delta_x);
    elseif ~isempty(dz)
        delta_z = dz;
        delta_x = (2 * pi) / (N * delta_z);
    else
        delta_x = alpha / 8;
        delta_z = (2 * pi) / (N * delta_x);
    end

    if center_atm
        z_center = F_mkt - constant_term;
    else
        z_center = 0;
    end

    z_half = ((N - 1) * delta_z) / 2;
    z1     = z_center - z_half;
    zn     = z_center + z_half;

    x_half = ((N - 1) * delta_x) / 2;
    x1     = -x_half;
    xn     =  x_half;

    x_vec = x1 : delta_x : xn;   % Frequency grid u (1 x N)
    z_vec = z1 : delta_z : zn;   % Modified strike grid z (1 x N)

    %% 4. Damped Fourier integrand evaluation on R
    % Convention: phi(u) = E[exp(i * u * Y_hat)], evaluated at u = x - i*alpha
    u_shifted = x_vec - 1i * alpha;
    integrand = char_func(u_shifted) ./ ((alpha + 1i * x_vec) .^ 2);

    %% 5. Bilateral FFT inversion with phase correction at both endpoints
    j_idx        = 0 : (N - 1);
    fft_input    = integrand .* exp(-1i * j_idx * delta_x * z1);
    pre_factor   = delta_x * exp(-1i * x1 * z_vec);
    integral_val = real(pre_factor .* fft(fft_input));

    % Remove exponential damping factor exp(-alpha * z_vec) and apply discount / (2*pi)
    call_grid = df .* (exp(-alpha * z_vec) / (2 * pi)) .* integral_val;


    %% 6. Interpolate FFT call prices onto target modified strikes z_star
    if numel(z_vec) < 2 || numel(call_grid) < 2 || any(~isfinite(z_vec)) || any(~isfinite(call_grid))
        fprintf('\n--- [DEBUG CallPricing] ANOMALY DETECTED ---\n');
        fprintf('  Times      : t0 = %.4f, T_opt = %.4f, T1 = %.4f, T2 = %.4f (T_opt > T1: %d)\n', ...
                t0, T_opt, T1, T2, T_opt > T1);
        fprintf('  Params     : beta = [%.4g, %.4g], eta = [%.4g, %.4g], kappa = [%.4g, %.4g]\n', ...
                beta(1), beta(2), eta(1), eta(2), params.kappa(1), params.kappa(2));
        fprintf('  Swap coeff : c = [%.4e, %.4e], C_det = %.4e\n', c(1), c(2), constant_term);
        fprintf('  Shift/Grid : alpha = %.4e, delta_x = %.4e, delta_z = %.4e\n', alpha, delta_x, delta_z);
        fprintf('  Sizes      : numel(x_vec) = %d, numel(z_vec) = %d, numel(call_grid) = %d\n', ...
                numel(x_vec), numel(z_vec), numel(call_grid));
        fprintf('  Non-finite : CF/integrand = %d/%d | fft_in = %d/%d | call_grid = %d/%d\n', ...
                sum(~isfinite(integrand)), numel(integrand), ...
                sum(~isfinite(fft_input)), numel(fft_input), ...
                sum(~isfinite(call_grid)), numel(call_grid));
        fprintf('--------------------------------------------\n');
    end

    price_interpolated = max(spline(z_vec, call_grid, z_star), 0);
    price_interpolated = max(spline(z_vec, call_grid, z_star), 0);

end