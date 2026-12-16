function VolSurfacePlot(vol_surface)
%VOLSURFACEPLOT Visualizza in 3D la superficie di volatilita' implicita
%   Input:
%       vol_surface - singolo elemento struct di volatility_surfaces

    [K_grid, T_grid] = meshgrid(vol_surface.strikes, vol_surface.tenors);

    figure('Name', char(vol_surface.name), 'Color', 'w');
    s = surf(K_grid, T_grid, vol_surface.vols * 100);
    s.EdgeColor = [0.25 0.25 0.25];
    s.LineWidth = 0.5;
    s.FaceAlpha = 0.92;

    colormap(parula);
    cb = colorbar;
    cb.Label.String = 'Implied Volatility (%)';

    xlabel('Strike K', 'FontWeight', 'bold');
    ylabel('Option Maturity T_{opt} (Years)', 'FontWeight', 'bold');
    zlabel('Implied Volatility (%)', 'FontWeight', 'bold');
    title(sprintf('Implied Volatility Surface — %s', vol_surface.name), 'FontSize', 12);

    grid on;
    box on;
    view(-38, 28);
end