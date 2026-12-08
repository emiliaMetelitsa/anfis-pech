function plot_scope(T_log, u_log, ttl, file)
% PLOT_SCOPE  Рисунок по данным осциллографов «Температура» и «Клапан u».
%   T_log = [t, Tref, T_ПИД, T_ANFIS],  u_log = [t, u_ПИД, u_ANFIS].
f = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 17 12]);
tl = tiledlayout(f, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, ttl, 'FontSize', 11);
ax1 = nexttile(tl, [2 1]);
plot(ax1, T_log(:,1), T_log(:,2), 'k-', 'LineWidth', 0.8); hold(ax1, 'on');
plot(ax1, T_log(:,1), T_log(:,3), '-', 'Color', [0 0.447 0.741], 'LineWidth', 1.6);
plot(ax1, T_log(:,1), T_log(:,4), '--', 'Color', [0.85 0.325 0.098], 'LineWidth', 1.6);
grid(ax1, 'on'); ylabel(ax1, 'T, °C');
legend(ax1, {'задание', 'ПИД', 'ANFIS'}, 'Location', 'southeast');
ax2 = nexttile(tl);
plot(ax2, u_log(:,1), u_log(:,2), '-', 'Color', [0 0.447 0.741], 'LineWidth', 1.4); hold(ax2, 'on');
plot(ax2, u_log(:,1), u_log(:,3), '--', 'Color', [0.85 0.325 0.098], 'LineWidth', 1.4);
grid(ax2, 'on'); ylabel(ax2, 'u, % хода'); xlabel(ax2, 'время, с');
legend(ax2, {'ПИД', 'ANFIS'}, 'Location', 'southeast');
linkaxes([ax1 ax2], 'x'); xlim(ax1, [0 max(T_log(:,1))]);
exportgraphics(f, file, 'Resolution', 200);
close(f);
end
