function val = JumpMeasure(x, kappa)
%JUMPMEASURE Analytical upper tail integral l^+(x) = int_x^inf l(z) dz
%   for the unit-mean, variance-kappa Inverse Gaussian subordinator

    C   = 1 / sqrt(2 * pi * kappa);
    lam = 1 / (2 * kappa);

    val = C .* ((2 ./ sqrt(x)) .* exp(-lam .* x) - 4 .* sqrt(pi .* lam) .* (1 - normcdf(sqrt(2 .* lam .* x))));
end