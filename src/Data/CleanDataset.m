function [forward_curve, volatility_surfaces, discount_factors] = CleanDataset(data)
%CLEANDATASET Estrae curva forward, volatility surfaces e discount factors

    t0 = datetime(2025, 11, 4);

    %% 1. Forward Curve (1:7 mensili, 8:14 trimestrali, 15:20 annuali)
    P = readtable(data, 'Sheet', 'Prices', 'VariableNamingRule', 'preserve');
    P = P(1:20, :);

    d_start = [datetime(2025, 12:18, 1)'; datetime(2026, 1:3:19, 1)'; datetime((2026:2031)', 1, 1)];
    d_end   = [dateshift(d_start(1:7), 'end', 'month') + days(1); ...
               dateshift(d_start(8:14) + calmonths(2), 'end', 'month') + days(1); ...
               datetime((2027:2032)', 1, 1)];

    T_exp = days(datetime(P{:,1}) - t0) / 365;
    T1    = days(d_start - t0) / 365;
    T2    = days(d_end - t0) / 365;
    names = string(P{:,2});
    price = double(P{:,3});

    idx = {1:7, 8:14, 15:20, 1:20};
    keys = {'monthly', 'quarterly', 'annual', 'all'};
    for k = 1:4
        forward_curve.(keys{k}) = struct('name', names(idx{k}), 'price', price(idx{k}), ...
            'T_exp', T_exp(idx{k}), 'T1', T1(idx{k}), 'T2', T2(idx{k}));
    end

    %% 2. Discount Factors 
    D = readcell(data, 'Sheet', 'Discounts');
    valid = ~cellfun(@(x) ismissing(string(x)) || strlength(strtrim(string(x))) == 0, D(1,:));
    D = D(:, valid);

    raw_dates = D(1, :)';
    if isdatetime(raw_dates{1})
        disc_dates = [raw_dates{:}]';
    else
        disc_dates = datetime(string(raw_dates), 'InputFormat', 'dd-MMM-yyyy', 'Locale', 'en_US');
    end

    T_d = days(disc_dates - t0) / 365;
    df  = cell2mat(D(2, :))';

    if T_d(1) > 0
        T_d = [0; T_d];
        df  = [1; df];
    end

    r = [0; -log(df(2:end)) ./ T_d(2:end)];
    r(1) = r(2);
    discount_factors = struct('t0', t0, 'T', T_d, 'df', df, 'zero_rates', r);

   %% 3. Volatility Surfaces
    sheets = {'2026 surface', '2028 surface'};
    years  = [2026, 2028];
    for s = 1:2
        M = readmatrix(data, 'Sheet', sheets{s});
        M = M(~all(isnan(M), 2), ~all(isnan(M), 1));
        vols = M(2:end, 2:end);
        if mean(vols(:), 'omitnan') > 3, vols = vols / 100; end

        T1_s   = days(datetime(years(s), 1, 1) - t0) / 365;
        T2_s   = days(datetime(years(s)+1, 1, 1) - t0) / 365;
        tenors = M(2:end, 1);

        % Match corresponding annual forward price via T1
        idx_ann = find(abs(forward_curve.annual.T1 - T1_s) < 1e-6, 1);
        if isempty(idx_ann)
            error('CleanDataset:MissingForward', 'No annual forward found for year %d.', years(s));
        end
        F_mkt = forward_curve.annual.price(idx_ann);

        % Compute discount factors at each option tenor (n_tenors x 1)
        df_s = arrayfun(@(T) GetDiscountFactor(discount_factors, 0, T), tenors);

        volatility_surfaces(s) = struct('name', string(sheets{s}), 'year', years(s), ...
            'T1', T1_s, 'T2', T2_s, ...
            'tenors', tenors, 'strikes', M(1, 2:end), 'vols', vols, ...
            'df', df_s, 'F_mkt', F_mkt);
    end
end