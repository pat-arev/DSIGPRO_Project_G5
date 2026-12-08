clear; clc; close all;

root_dir = fileparts(fileparts(mfilename('fullpath')));
data_dir = fullfile(root_dir, 'data');
fig_dir  = fullfile(root_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

%% Load data and build Laplacian
S = load(fullfile(data_dir, 'metr_la_ready.mat'));
speed_ms = double(S.speed) * 0.44704;   % mph to m/s
W_raw = double(S.W_raw);
[~, N] = size(speed_ms);

W = 0.5 * (W_raw + W_raw');
W(1:N+1:end) = 0;
G = graph(W);

deg = sum(W, 2);
L = diag(deg) - W;
L = 0.5 * (L + L');

%% Pick test snapshot closest to mean MAE (seed 11, p = 0.6, Delta = 10)
test_all = 151:2000;
test_rows = test_all(sum(speed_ms(test_all, :) > 0, 2) > 0);
n_test = numel(test_rows);

p_obs      = 0.6;
Delta      = 10.0;
fault_rate = 0.10;
seed       = 11;
v_cong     = 20.0;

lambda  = 1.0;
T_irls  = 8;
eps_reg = 1e-6;

snaps_all = generate_snapshots(speed_ms, test_rows, p_obs, Delta, fault_rate, seed);

snap_maes = zeros(n_test, 1);
for i = 1:n_test
    s_i = snaps_all(i);
    xr_i = solve_htgsp(s_i.y, s_i.obs, L, lambda, T_irls, eps_reg);
    em_i = s_i.valid & ~s_i.obs;
    snap_maes(i) = mean(abs(xr_i(em_i) - s_i.x_true(em_i)));
end

mae_mean = mean(snap_maes);
mae_med  = median(snap_maes);
sorted_maes = sort(snap_maes);
mae_p95  = sorted_maes(max(1, round(0.95 * n_test)));

[~, sel_idx] = min(abs(snap_maes - mae_mean));
row_used = test_rows(sel_idx);
snap     = snaps_all(sel_idx);

x_true   = snap.x_true;
valid    = snap.valid;
obs      = snap.obs;
y        = snap.y;
is_fault = snap.is_fault;

x_rec = solve_htgsp(y, obs, L, lambda, T_irls, eps_reg);

unobs_all   = ~obs;
unobs_valid = valid & ~obs;
obs_clean   = obs & ~is_fault;
obs_faulty  = obs & is_fault;
missing_nat = ~valid;

abs_err_unobs = abs(x_rec(unobs_valid) - x_true(unobs_valid));
mae_unobs  = mean(abs_err_unobs);
rmse_unobs = sqrt(mean(abs_err_unobs.^2));
cong_pct   = 100 * mean(x_true(valid) < v_cong);

% 288 snaps/day starting 2012-03-01 00:00 Thu
day_id = floor((row_used - 1) / 288) + 1;
day_names = {'Thu', 'Fri', 'Sat', 'Sun', 'Mon', 'Tue', 'Wed'};
slot = mod(row_used - 1, 288);
hh = floor(slot / 12);
mm = mod(slot, 12) * 5;

fprintf('=== HT-GSP Single-Snapshot Demo ===\n');
fprintf('Selection rule    : closest to mean of per-snapshot HT-GSP unobserved MAEs (test 151:2000, n=%d, p=%.1f, Delta=%.0f m/s, seed=%d)\n', ...
    n_test, p_obs, Delta, seed);
fprintf('Per-snapshot MAE  : mean = %.3f m/s, median = %.3f m/s, 95th pct = %.3f m/s\n', ...
    mae_mean, mae_med, mae_p95);
fprintf('Selected row      : %d (Day %d, 2012-03-%02d %s %02d:%02d)\n', ...
    row_used, day_id, day_id, day_names{day_id}, hh, mm);
fprintf('Congested share   : %.1f%% (< %.0f m/s)\n', cong_pct, v_cong);
fprintf('Node counts (N=%d): observed = %d, faulty = %d, unobserved = %d (%d valid, %d native-missing)\n', ...
    N, sum(obs), sum(obs_faulty), sum(unobs_all), sum(unobs_valid), sum(missing_nat));
fprintf('Unobserved-node MAE  : %.3f m/s\n', mae_unobs);
fprintf('Unobserved-node RMSE : %.3f m/s\n', rmse_unobs);

%% Graph layout
fig_tmp = figure('Visible', 'off');
ax_tmp = axes(fig_tmp);
rng(11, 'twister');
h_tmp = plot(ax_tmp, G, 'Layout', 'force');
X_pos = h_tmp.XData(:);
Y_pos = h_tmp.YData(:);
close(fig_tmp);

dx = max(X_pos) - min(X_pos);
dy = max(Y_pos) - min(Y_pos);
x_pad_l = 0.08 * dx;
x_pad_r = 0.24 * dx;
y_pad = 0.05 * dy;
xl = [min(X_pos) - x_pad_l, max(X_pos) + x_pad_r];
yl = [min(Y_pos) - y_pad, max(Y_pos) + y_pad];
graph_aspect = diff(xl) / diff(yl);

%% Plot 2x2 single-column demo figure
clim_spd = [0, ceil(max([x_true(valid); x_rec]))];

err_ctrl_x = [0.00, 0.25, 0.55, 0.80, 1.00];
err_ctrl_c = [1.00, 0.96, 0.78; ...
              0.99, 0.75, 0.35; ...
              0.94, 0.40, 0.14; ...
              0.76, 0.09, 0.12; ...
              0.40, 0.00, 0.08];
cmap_err = interp1(err_ctrl_x, err_ctrl_c, linspace(0, 1, 256));
clim_err = [0, ceil(max(abs_err_unobs))];

fig_w   = 3.48;
m_side  = 0.04;
gap_x   = 0.08;
pw      = (fig_w - 2 * m_side - gap_x) / 2;
ph      = min(1.04, pw / graph_aspect);

cb_y    = 0.35;
cb_h    = 0.09;
y_bot   = cb_y + cb_h + 0.08;
gap_y   = 0.20;
y_top   = y_bot + ph + gap_y;
m_top   = 0.19;
fig_h   = y_top + ph + m_top;

pos_a = [m_side,            y_top, pw, ph];
pos_b = [m_side + pw + gap_x, y_top, pw, ph];
pos_c = [m_side,            y_bot, pw, ph];
pos_d = [m_side + pw + gap_x, y_bot, pw, ph];

fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, fig_w, fig_h], 'Color', 'w');

edge_col = [0.74, 0.74, 0.74];
ms_node  = 9.5;

ax_a = axes(fig, 'Units', 'inches', 'Position', pos_a);
draw_graph_edges(ax_a, G, X_pos, Y_pos, edge_col);
hold(ax_a, 'on');
if any(missing_nat)
    scatter(ax_a, X_pos(missing_nat), Y_pos(missing_nat), ms_node, ...
        'MarkerFaceColor', 'none', 'MarkerEdgeColor', [0.55, 0.55, 0.55], 'LineWidth', 0.6);
end
scatter(ax_a, X_pos(valid), Y_pos(valid), ms_node, x_true(valid), 'filled', ...
    'MarkerEdgeColor', [0.25, 0.25, 0.25], 'LineWidth', 0.2);
colormap(ax_a, parula);
clim(ax_a, clim_spd);
style_graph_ax(ax_a, xl, yl, '(a) True');

ax_b = axes(fig, 'Units', 'inches', 'Position', pos_b);
draw_graph_edges(ax_b, G, X_pos, Y_pos, edge_col);
hold(ax_b, 'on');
h_unobs = scatter(ax_b, X_pos(unobs_all), Y_pos(unobs_all), ms_node, ...
    'MarkerFaceColor', 'w', 'MarkerEdgeColor', [0.55, 0.55, 0.55], 'LineWidth', 0.6, ...
    'DisplayName', 'Unobs.');
scatter(ax_b, X_pos(obs_clean), Y_pos(obs_clean), ms_node, y(obs_clean), 'filled', ...
    'MarkerEdgeColor', [0.25, 0.25, 0.25], 'LineWidth', 0.2, 'HandleVisibility', 'off');
scatter(ax_b, X_pos(obs_faulty), Y_pos(obs_faulty), ms_node + 7, y(obs_faulty), 'filled', ...
    'MarkerEdgeColor', [0.85, 0.05, 0.05], 'LineWidth', 1.1, 'HandleVisibility', 'off');
h_fault = scatter(ax_b, NaN, NaN, ms_node + 5, ...
    'MarkerFaceColor', [0.88, 0.88, 0.88], 'MarkerEdgeColor', [0.85, 0.05, 0.05], ...
    'LineWidth', 1.1, 'DisplayName', 'Faulty');
colormap(ax_b, parula);
clim(ax_b, clim_spd);
style_graph_ax(ax_b, xl, yl, '(b) Input (masked+faulty)');
lg_b = legend(ax_b, [h_unobs, h_fault], 'Location', 'east', ...
    'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');
lg_b.Color = [1, 1, 1];
lg_b.ItemTokenSize = [8, 8];

ax_c = axes(fig, 'Units', 'inches', 'Position', pos_c);
draw_graph_edges(ax_c, G, X_pos, Y_pos, edge_col);
hold(ax_c, 'on');
scatter(ax_c, X_pos, Y_pos, ms_node, x_rec, 'filled', ...
    'MarkerEdgeColor', [0.25, 0.25, 0.25], 'LineWidth', 0.2);
colormap(ax_c, parula);
clim(ax_c, clim_spd);
style_graph_ax(ax_c, xl, yl, '(c) HT-GSP recon.');

ax_d = axes(fig, 'Units', 'inches', 'Position', pos_d);
draw_graph_edges(ax_d, G, X_pos, Y_pos, edge_col);
hold(ax_d, 'on');
h_obs_d = scatter(ax_d, X_pos(obs), Y_pos(obs), ms_node * 0.72, ...
    'MarkerFaceColor', [0.82, 0.82, 0.82], 'MarkerEdgeColor', [0.68, 0.68, 0.68], ...
    'LineWidth', 0.25, 'DisplayName', 'Obs.');
if any(missing_nat)
    scatter(ax_d, X_pos(missing_nat), Y_pos(missing_nat), ms_node * 0.72, ...
        'MarkerFaceColor', 'none', 'MarkerEdgeColor', [0.68, 0.68, 0.68], ...
        'LineWidth', 0.5, 'HandleVisibility', 'off');
end
scatter(ax_d, X_pos(unobs_valid), Y_pos(unobs_valid), ms_node + 2.5, abs_err_unobs, 'filled', ...
    'MarkerEdgeColor', [0.25, 0.25, 0.25], 'LineWidth', 0.3, 'HandleVisibility', 'off');
colormap(ax_d, cmap_err);
clim(ax_d, clim_err);
style_graph_ax(ax_d, xl, yl, '(d) Abs. error (unobs.)');
lg_d = legend(ax_d, h_obs_d, 'Location', 'east', ...
    'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');
lg_d.Color = [1, 1, 1];
lg_d.ItemTokenSize = [8, 8];

cb_spd = colorbar(ax_c, 'Location', 'southoutside');
cb_spd.Units = 'inches';
cb_spd.Position = [pos_c(1) + 0.05, cb_y, pos_c(3) - 0.10, cb_h];
cb_spd.Label.String = 'Speed (m/s)';
cb_spd.Label.FontName = 'Times New Roman';
cb_spd.Label.FontSize = 8.5;
cb_spd.FontName = 'Times New Roman';
cb_spd.FontSize = 8;

cb_err = colorbar(ax_d, 'Location', 'southoutside');
cb_err.Units = 'inches';
cb_err.Position = [pos_d(1) + 0.05, cb_y, pos_d(3) - 0.10, cb_h];
cb_err.Label.String = 'Abs. error (m/s)';
cb_err.Label.FontName = 'Times New Roman';
cb_err.Label.FontSize = 8.5;
cb_err.FontName = 'Times New Roman';
cb_err.FontSize = 8;

ax_c.Position = pos_c;
ax_d.Position = pos_d;

out_fig = fullfile(fig_dir, 'Fig6_Demo_Recon.png');
exportgraphics(fig, out_fig, 'Resolution', 300);
close(fig);
fprintf('Exported %s (300 DPI, %.2f x %.2f in).\n', out_fig, fig_w, fig_h);

%% Helpers

function draw_graph_edges(ax, G, X_pos, Y_pos, edge_col)
    plot(ax, G, 'XData', X_pos, 'YData', Y_pos, ...
        'Marker', 'none', 'NodeLabel', {}, ...
        'EdgeColor', edge_col, 'EdgeAlpha', 0.45, 'LineWidth', 0.4, ...
        'HandleVisibility', 'off');
end

function style_graph_ax(ax, xl, yl, title_str)
    axis(ax, 'equal');
    xlim(ax, xl);
    ylim(ax, yl);
    xticks(ax, []);
    yticks(ax, []);
    set(ax, 'XColor', [0.80, 0.80, 0.80], 'YColor', [0.80, 0.80, 0.80], ...
        'Box', 'on', 'LineWidth', 0.5, 'FontName', 'Times New Roman', 'FontSize', 8);
    title(ax, title_str, 'FontName', 'Times New Roman', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', 'k');
end

function snaps = generate_snapshots(speed_ms, row_indices, p_obs, Delta, fault_rate, seed)
    rng(seed, 'twister');
    n_snaps = numel(row_indices);
    N = size(speed_ms, 2);
    k_sample = round(p_obs * N);
    snaps = repmat(struct('x_true', [], 'valid', [], 'obs', [], 'y', [], 'is_fault', []), n_snaps, 1);

    for i = 1:n_snaps
        x_true = speed_ms(row_indices(i), :)';
        valid = (x_true > 0);

        s_rand = false(N, 1);
        if k_sample >= N
            s_rand(:) = true;
        else
            s_rand(randperm(N, k_sample)) = true;
        end
        obs = s_rand & valid;

        obs_idx = find(obs);
        n_fault = max(1, round(fault_rate * numel(obs_idx)));
        fault_sel = obs_idx(randperm(numel(obs_idx), n_fault));
        signs = 2 * (rand(n_fault, 1) > 0.5) - 1;

        y = x_true;
        y(fault_sel) = y(fault_sel) + signs * Delta;
        is_fault = false(N, 1);
        is_fault(fault_sel) = true;

        snaps(i).x_true = x_true;
        snaps(i).valid = valid;
        snaps(i).obs = obs;
        snaps(i).y = y;
        snaps(i).is_fault = is_fault;
    end
end

function x_rec = solve_htgsp(y, obs, L, lambda, T_irls, eps_reg)
    N = numel(y);
    m = double(obs);
    y_bar = (m' * y) / sum(m);
    y_tilde = zeros(N, 1);
    y_tilde(obs) = y(obs) - y_bar;

    q = ones(N, 1);
    lamL = lambda * L;
    diag_idx = 1:N+1:N*N;
    x_tilde = zeros(N, 1);

    for iter = 1:T_irls
        mq = m .* q;
        A = lamL;
        A(diag_idx) = A(diag_idx) + (mq + eps_reg)';
        x_tilde = A \ (mq .* y_tilde);

        r_obs = y_tilde(obs) - x_tilde(obs);
        sigma_hat = max(1.4826 * calc_mad(r_obs), 1e-6);
        delta = 1.345 * sigma_hat;
        abs_r = abs(r_obs);
        q_obs = ones(size(abs_r));
        exceed = abs_r > delta;
        q_obs(exceed) = delta ./ abs_r(exceed);
        q(:) = 1;
        q(obs) = q_obs;
    end
    x_rec = x_tilde + y_bar;
end

function m = calc_mad(v)
    med = median(v);
    m = median(abs(v - med));
end
