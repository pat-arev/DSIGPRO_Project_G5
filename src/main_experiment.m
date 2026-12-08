clear; clc; close all;

root_dir = fileparts(fileparts(mfilename('fullpath')));
data_dir = fullfile(root_dir, 'data');
res_dir  = fullfile(root_dir, 'results');
fig_dir  = fullfile(root_dir, 'figures');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

%% Load data and build Laplacian
fprintf('=== HT-GSP Experiment on METR-LA ===\n');
S = load(fullfile(data_dir, 'metr_la_ready.mat'));
speed_ms = double(S.speed) * 0.44704;   % mph to m/s
W_raw = double(S.W_raw);
[T_total, N] = size(speed_ms);
fprintf('Loaded speed: %d snapshots x %d sensors (converted to m/s).\n', T_total, N);

W = 0.5 * (W_raw + W_raw');
W(1:N+1:end) = 0;
G = graph(W);
comp_bins = conncomp(G);
n_comp = max(comp_bins);
comp_sizes = accumarray(comp_bins(:), 1);
isolated_nodes = find(sum(W, 2) == 0);
fprintf('Graph connectivity: %d component(s), sizes = %s, isolated node(s) = %s.\n', ...
    n_comp, mat2str(comp_sizes'), mat2str(isolated_nodes'));

deg = sum(W, 2);
L = diag(deg) - W;
L = 0.5 * (L + L');

%% Experiment settings
val_all = 1:150;
test_all = 151:2000;
val_valid_counts = sum(speed_ms(val_all, :) > 0, 2);
val_rows = val_all(val_valid_counts > 0);
skipped_val = val_all(val_valid_counts == 0);

test_valid_counts = sum(speed_ms(test_all, :) > 0, 2);
test_rows = test_all(test_valid_counts > 0);
skipped_test = test_all(test_valid_counts == 0);

test_day_ids = floor((test_rows - 1) / 288) + 1;
day_labels = {'Day 1 (Thu PM)', 'Day 2 (Fri)', 'Day 3 (Sat)', 'Day 4 (Sun)', ...
              'Day 5 (Mon)', 'Day 6 (Tue)', 'Day 7 (Wed)'};
n_days = numel(day_labels);

fprintf('Chronological split:\n');
fprintf('  Validation 1:150    -> %d valid snapshots (skipped %d all-zero outage rows: %s)\n', ...
    numel(val_rows), numel(skipped_val), mat2str(skipped_val));
fprintf('  Test       151:2000 -> %d valid snapshots across %d calendar days (skipped %d all-zero outage rows)\n', ...
    numel(test_rows), n_days, numel(skipped_test));

v_cong = 20.0;
test_block_valid = speed_ms(test_rows, :);
test_pos_vals = test_block_valid(test_block_valid > 0);
cong_pct_total = 100 * mean(test_pos_vals < v_cong);
fprintf('  Test regime share: %.2f%% congested (< %.0f m/s), %.2f%% free-flow (>= %.0f m/s).\n', ...
    cong_pct_total, v_cong, 100 - cong_pct_total, v_cong);

p_grid = [0.2, 0.4, 0.6, 0.8, 1.0];
seeds = [11, 22, 33, 44, 55];
n_seeds = numel(seeds);
Delta_default = 10.0;
Delta_grid = [4, 6, 8, 10, 12, 15];
fault_rate = 0.10;
T_irls = 8;
eps_reg = 1e-6;
k_nn = 5;
B_boot = 10000;

lambda_grid = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];
kappa_grid = 1.5:0.25:8.0;
tau_raw_grid = 1.0:0.25:10.0;
kz_grid = 1.0:0.25:8.0;

mu_sens = zeros(N, 1);
sd_sens = zeros(N, 1);
val_block = speed_ms(val_rows, :);
global_sd = std(val_block(val_block > 0));
for j = 1:N
    vj = val_block(val_block(:, j) > 0, j);
    if numel(vj) >= 2
        mu_sens(j) = mean(vj);
        sd_sens(j) = max(std(vj), 1e-3);
    else
        mu_sens(j) = mean(val_block(val_block > 0));
        sd_sens(j) = max(global_sd, 1e-3);
    end
end

%% Validation tuning (1:150)
fprintf('\n--- Validation Tuning (1:150, p = 0.6, Delta = 10 m/s, 5 seeds) ---\n');
p_tune = 0.6;
val_snaps_all = cell(n_seeds, 1);
for si = 1:n_seeds
    val_snaps_all{si} = generate_snapshots(speed_ms, val_rows, p_tune, Delta_default, fault_rate, seeds(si));
end

val_mae_tik = zeros(size(lambda_grid));
val_auc_tik = zeros(size(lambda_grid));
val_mae_ht  = zeros(size(lambda_grid));
val_auc_ht  = zeros(size(lambda_grid));

for li = 1:numel(lambda_grid)
    lam = lambda_grid(li);
    mt = 0; at = 0; mh = 0; ah = 0;
    for si = 1:n_seeds
        [m1, ~, a1] = eval_recon_auc(val_snaps_all{si}, @(y, obs) solve_tikhonov(y, obs, L, lam, eps_reg), false);
        [m2, ~, a2] = eval_recon_auc(val_snaps_all{si}, @(y, obs) solve_htgsp(y, obs, L, lam, T_irls, eps_reg), false);
        mt = mt + m1; at = at + a1; mh = mh + m2; ah = ah + a2;
    end
    val_mae_tik(li) = mt / n_seeds;
    val_auc_tik(li) = at / n_seeds;
    val_mae_ht(li)  = mh / n_seeds;
    val_auc_ht(li)  = ah / n_seeds;
end

J_tik = 0.5 * minmax_norm(val_mae_tik) + 0.5 * minmax_norm(1 - val_auc_tik);
J_ht  = 0.5 * minmax_norm(val_mae_ht)  + 0.5 * minmax_norm(1 - val_auc_ht);
[~, idx_tik] = min(J_tik);
[~, idx_ht]  = min(J_ht);
lam_tik = lambda_grid(idx_tik);
lam_ht  = lambda_grid(idx_ht);

val_snaps_cat = vertcat(val_snaps_all{:});

kz_b1 = tune_zscore_thresh(val_snaps_cat, mu_sens, sd_sens, kz_grid);
[tau_b2, kappa_abl] = tune_residual_thresh(val_snaps_cat, @(y, obs) solve_tikhonov(y, obs, L, lam_tik, eps_reg), tau_raw_grid, kappa_grid);
[~,      kappa_ht]  = tune_residual_thresh(val_snaps_cat, @(y, obs) solve_htgsp(y, obs, L, lam_ht, T_irls, eps_reg), tau_raw_grid, kappa_grid);

fprintf('Tuned hyperparameters (Validation 1:150):\n');
fprintf('  Baseline 1 (k-NN + z-score):   kappa_z   = %.2f\n', kz_b1);
fprintf('  Baseline 2 (Tikhonov + raw):   lambda    = %.2f, tau_raw = %.2f m/s\n', lam_tik, tau_b2);
fprintf('  Ablation   (Tikhonov + MAD):   lambda    = %.2f, kappa   = %.2f\n', lam_tik, kappa_abl);
fprintf('  Proposed   (HT-GSP   + MAD):   lambda    = %.2f, kappa   = %.2f\n', lam_ht,  kappa_ht);

%% Main test sweep (151:2000)
fprintf('\n--- Test Evaluation (151:2000, %d valid snaps, 5 seeds, Delta = 10 m/s) ---\n', numel(test_rows));
method_names = {'Baseline1_kNN_Z', 'Baseline2_Tik_Raw', 'Ablation_Tik_MAD', 'Proposed_HTGSP'};
n_methods = numel(method_names);
n_p = numel(p_grid);

M_mae  = zeros(n_p, n_methods, n_seeds);
M_rmse = zeros(n_p, n_methods, n_seeds);
M_mae_all  = zeros(n_p, n_methods, n_seeds);
M_rmse_all = zeros(n_p, n_methods, n_seeds);
M_flt_mae  = zeros(n_p, n_methods, n_seeds);
M_cong_mae  = zeros(n_p, n_methods, n_seeds);
M_cong_rmse = zeros(n_p, n_methods, n_seeds);
M_free_mae  = zeros(n_p, n_methods, n_seeds);
M_free_rmse = zeros(n_p, n_methods, n_seeds);
M_prec = zeros(n_p, n_methods, n_seeds);
M_rec  = zeros(n_p, n_methods, n_seeds);
M_f1   = zeros(n_p, n_methods, n_seeds);
M_auc  = zeros(n_p, n_methods, n_seeds);
M_time = zeros(n_p, n_methods, n_seeds);

Day_abs     = zeros(n_p, n_methods, n_days);
Day_sq      = zeros(n_p, n_methods, n_days);
Day_cnt     = zeros(n_p, n_methods, n_days);
Day_tp      = zeros(n_p, n_methods, n_days);
Day_fp      = zeros(n_p, n_methods, n_days);
Day_fn      = zeros(n_p, n_methods, n_days);
Day_auc_sum = zeros(n_p, n_methods, n_days);
Day_auc_cnt = zeros(n_p, n_methods, n_days);

for pi = 1:n_p
    p_val = p_grid(pi);
    score_all_only = (p_val >= 1.0 - 1e-12);
    for si = 1:n_seeds
        snaps = generate_snapshots(speed_ms, test_rows, p_val, Delta_default, fault_rate, seeds(si));
        [res, dstat] = evaluate_all_methods(snaps, W, L, k_nn, mu_sens, sd_sens, ...
            lam_tik, lam_ht, T_irls, eps_reg, kz_b1, tau_b2, kappa_abl, kappa_ht, ...
            score_all_only, v_cong, test_day_ids, n_days);
        for mi = 1:n_methods
            M_mae(pi, mi, si)       = res(mi).mae;
            M_rmse(pi, mi, si)      = res(mi).rmse;
            M_mae_all(pi, mi, si)   = res(mi).mae_all;
            M_rmse_all(pi, mi, si)  = res(mi).rmse_all;
            M_flt_mae(pi, mi, si)   = res(mi).flt_mae;
            M_cong_mae(pi, mi, si)  = res(mi).cong_mae;
            M_cong_rmse(pi, mi, si) = res(mi).cong_rmse;
            M_free_mae(pi, mi, si)  = res(mi).free_mae;
            M_free_rmse(pi, mi, si) = res(mi).free_rmse;
            M_prec(pi, mi, si)      = res(mi).prec;
            M_rec(pi, mi, si)       = res(mi).rec;
            M_f1(pi, mi, si)        = res(mi).f1;
            M_auc(pi, mi, si)       = res(mi).auc;
            M_time(pi, mi, si)      = res(mi).ms_per_snap;
        end
        Day_abs(pi, :, :)     = squeeze(Day_abs(pi, :, :))     + dstat.abs;
        Day_sq(pi, :, :)      = squeeze(Day_sq(pi, :, :))      + dstat.sq;
        Day_cnt(pi, :, :)     = squeeze(Day_cnt(pi, :, :))     + dstat.cnt;
        Day_tp(pi, :, :)      = squeeze(Day_tp(pi, :, :))      + dstat.tp;
        Day_fp(pi, :, :)      = squeeze(Day_fp(pi, :, :))      + dstat.fp;
        Day_fn(pi, :, :)      = squeeze(Day_fn(pi, :, :))      + dstat.fn;
        Day_auc_sum(pi, :, :) = squeeze(Day_auc_sum(pi, :, :)) + dstat.auc_sum;
        Day_auc_cnt(pi, :, :) = squeeze(Day_auc_cnt(pi, :, :)) + dstat.auc_cnt;
    end

    domain_str = 'unobserved valid';
    if score_all_only, domain_str = 'all valid (denoising)'; end
    fprintf('\np = %.1f (Reconstruction domain: %s)\n', p_val, domain_str);
    fprintf('%-19s | %-15s | %-15s | %-13s | %-13s | %-13s | %-13s | %-11s\n', ...
        'Method', 'MAE (m/s)', 'RMSE (m/s)', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'Time (ms)');
    fprintf('%s\n', repmat('-', 1, 122));
    for mi = 1:n_methods
        fprintf('%-19s | %6.3f +/- %4.3f | %6.3f +/- %4.3f | %5.3f +/- %4.3f | %5.3f +/- %4.3f | %5.3f +/- %4.3f | %5.3f +/- %4.3f | %4.2f +/- %3.2f\n', ...
            method_names{mi}, ...
            mean(M_mae(pi, mi, :)),  std(M_mae(pi, mi, :), 0), ...
            mean(M_rmse(pi, mi, :)), std(M_rmse(pi, mi, :), 0), ...
            mean(M_prec(pi, mi, :)), std(M_prec(pi, mi, :), 0), ...
            mean(M_rec(pi, mi, :)),  std(M_rec(pi, mi, :), 0), ...
            mean(M_f1(pi, mi, :)),   std(M_f1(pi, mi, :), 0), ...
            mean(M_auc(pi, mi, :)),  std(M_auc(pi, mi, :), 0), ...
            mean(M_time(pi, mi, :)), std(M_time(pi, mi, :), 0));
    end
    fprintf('  [Faulty-node MAE (m/s): k-NN=%.2f, Tik=%.2f, HT-GSP=%.2f | All-valid MAE: k-NN=%.2f, Tik=%.2f, HT-GSP=%.2f]\n', ...
        mean(M_flt_mae(pi, 1, :)), mean(M_flt_mae(pi, 2, :)), mean(M_flt_mae(pi, 4, :)), ...
        mean(M_mae_all(pi, 1, :)), mean(M_mae_all(pi, 2, :)), mean(M_mae_all(pi, 4, :)));
end

fprintf('\n--- Diagnostic Regime Breakdown (conditioned on x_true: Congested < %.0f m/s [%.2f%%] vs. Free-Flow >= %.0f m/s [%.2f%%]) ---\n', ...
    v_cong, cong_pct_total, v_cong, 100 - cong_pct_total);
fprintf('%-4s | %-28s | %-28s | %-28s | %-28s\n', ...
    'p', 'Congested MAE (kNN/Tik/HT)', 'Congested RMSE (kNN/Tik/HT)', 'Free-Flow MAE (kNN/Tik/HT)', 'Free-Flow RMSE (kNN/Tik/HT)');
fprintf('%s\n', repmat('-', 1, 128));
for pi = 1:n_p
    fprintf('%4.1f | %6.3f / %6.3f / %6.3f     | %6.3f / %6.3f / %6.3f     | %6.3f / %6.3f / %6.3f     | %6.3f / %6.3f / %6.3f\n', ...
        p_grid(pi), ...
        mean(M_cong_mae(pi, 1, :)),  mean(M_cong_mae(pi, 2, :)),  mean(M_cong_mae(pi, 4, :)), ...
        mean(M_cong_rmse(pi, 1, :)), mean(M_cong_rmse(pi, 2, :)), mean(M_cong_rmse(pi, 4, :)), ...
        mean(M_free_mae(pi, 1, :)),  mean(M_free_mae(pi, 2, :)),  mean(M_free_mae(pi, 4, :)), ...
        mean(M_free_rmse(pi, 1, :)), mean(M_free_rmse(pi, 2, :)), mean(M_free_rmse(pi, 4, :)));
end

pi_nom = find(abs(p_grid - p_tune) < 1e-12, 1);
fprintf('\n--- Per-Day Temporal Breakdown at p = 0.6 (Delta = 10 m/s, 5-seed pooled) ---\n');
fprintf('%-15s | %-5s | %-6s | %-15s | %-15s | %-15s | %-15s\n', ...
    'Day', 'Snaps', 'Cong%', 'MAE Tik/HT (d)', 'RMSE Tik/HT (d)', 'F1 Abl/HT (d)', 'AUC Tik/HT (d)');
fprintf('%s\n', repmat('-', 1, 108));
day_valid_n = zeros(n_days, 1);
day_cong_pct = zeros(n_days, 1);
for d = 1:n_days
    d_rows = test_rows(test_day_ids == d);
    day_valid_n(d) = numel(d_rows);
    blk = speed_ms(d_rows, :);
    pv = blk(blk > 0);
    day_cong_pct(d) = 100 * mean(pv < v_cong);

    mae_t = Day_abs(pi_nom, 3, d) / Day_cnt(pi_nom, 3, d);
    mae_h = Day_abs(pi_nom, 4, d) / Day_cnt(pi_nom, 4, d);
    rmse_t = sqrt(Day_sq(pi_nom, 3, d) / Day_cnt(pi_nom, 3, d));
    rmse_h = sqrt(Day_sq(pi_nom, 4, d) / Day_cnt(pi_nom, 4, d));
    [~, ~, f1_t] = calc_prf1(Day_tp(pi_nom, 3, d), Day_fp(pi_nom, 3, d), Day_fn(pi_nom, 3, d));
    [~, ~, f1_h] = calc_prf1(Day_tp(pi_nom, 4, d), Day_fp(pi_nom, 4, d), Day_fn(pi_nom, 4, d));
    auc_t = Day_auc_sum(pi_nom, 3, d) / Day_auc_cnt(pi_nom, 3, d);
    auc_h = Day_auc_sum(pi_nom, 4, d) / Day_auc_cnt(pi_nom, 4, d);

    fprintf('%-15s | %5d | %5.1f%% | %5.3f/%5.3f (%+.3f) | %5.3f/%5.3f (%+.3f) | %5.3f/%5.3f (%+.3f) | %5.3f/%5.3f (%+.3f)\n', ...
        day_labels{d}, day_valid_n(d), day_cong_pct(d), ...
        mae_t, mae_h, mae_h - mae_t, ...
        rmse_t, rmse_h, rmse_h - rmse_t, ...
        f1_t, f1_h, f1_h - f1_t, ...
        auc_t, auc_h, auc_h - auc_t);
end

fprintf('\n--- Day-Level Block Bootstrap 95%% CIs (B = %d whole-day resamples; HT-GSP minus Tikhonov+MAD) ---\n', B_boot);
fprintf('%-4s | %-24s | %-24s | %-24s | %-24s\n', ...
    'p', 'Delta MAE (m/s) [95% CI]', 'Delta RMSE (m/s) [95% CI]', 'Delta F1 [95% CI]', 'Delta ROC-AUC [95% CI]');
fprintf('%s\n', repmat('-', 1, 112));

Boot_dMAE  = zeros(n_p, 3);
Boot_dRMSE = zeros(n_p, 3);
Boot_dF1   = zeros(n_p, 3);
Boot_dAUC  = zeros(n_p, 3);

rng(2026, 'twister');
boot_idx = randi(n_days, n_days, B_boot);
for pi = 1:n_p
    a_t = squeeze(Day_abs(pi, 3, :));     a_h = squeeze(Day_abs(pi, 4, :));
    q_t = squeeze(Day_sq(pi, 3, :));      q_h = squeeze(Day_sq(pi, 4, :));
    c_t = squeeze(Day_cnt(pi, 3, :));     c_h = squeeze(Day_cnt(pi, 4, :));
    tp_t = squeeze(Day_tp(pi, 3, :));     tp_h = squeeze(Day_tp(pi, 4, :));
    fp_t = squeeze(Day_fp(pi, 3, :));     fp_h = squeeze(Day_fp(pi, 4, :));
    fn_t = squeeze(Day_fn(pi, 3, :));     fn_h = squeeze(Day_fn(pi, 4, :));
    us_t = squeeze(Day_auc_sum(pi, 3, :)); us_h = squeeze(Day_auc_sum(pi, 4, :));
    uc_t = squeeze(Day_auc_cnt(pi, 3, :)); uc_h = squeeze(Day_auc_cnt(pi, 4, :));

    pt_dMAE  = (sum(a_h)/sum(c_h)) - (sum(a_t)/sum(c_t));
    pt_dRMSE = sqrt(sum(q_h)/sum(c_h)) - sqrt(sum(q_t)/sum(c_t));
    pt_f1_h  = 2*sum(tp_h) / (2*sum(tp_h) + sum(fp_h) + sum(fn_h));
    pt_f1_t  = 2*sum(tp_t) / (2*sum(tp_t) + sum(fp_t) + sum(fn_t));
    pt_dF1   = pt_f1_h - pt_f1_t;
    pt_dAUC  = (sum(us_h)/sum(uc_h)) - (sum(us_t)/sum(uc_t));

    b_mae_h  = sum(a_h(boot_idx), 1) ./ sum(c_h(boot_idx), 1);
    b_mae_t  = sum(a_t(boot_idx), 1) ./ sum(c_t(boot_idx), 1);
    b_rmse_h = sqrt(sum(q_h(boot_idx), 1) ./ sum(c_h(boot_idx), 1));
    b_rmse_t = sqrt(sum(q_t(boot_idx), 1) ./ sum(c_t(boot_idx), 1));
    b_tp_h = sum(tp_h(boot_idx), 1); b_fp_h = sum(fp_h(boot_idx), 1); b_fn_h = sum(fn_h(boot_idx), 1);
    b_tp_t = sum(tp_t(boot_idx), 1); b_fp_t = sum(fp_t(boot_idx), 1); b_fn_t = sum(fn_t(boot_idx), 1);
    b_f1_h = 2*b_tp_h ./ (2*b_tp_h + b_fp_h + b_fn_h);
    b_f1_t = 2*b_tp_t ./ (2*b_tp_t + b_fp_t + b_fn_t);
    b_auc_h = sum(us_h(boot_idx), 1) ./ sum(uc_h(boot_idx), 1);
    b_auc_t = sum(us_t(boot_idx), 1) ./ sum(uc_t(boot_idx), 1);

    ci_mae  = calc_ci95(b_mae_h  - b_mae_t);
    ci_rmse = calc_ci95(b_rmse_h - b_rmse_t);
    ci_f1   = calc_ci95(b_f1_h   - b_f1_t);
    ci_auc  = calc_ci95(b_auc_h  - b_auc_t);

    Boot_dMAE(pi, :)  = [pt_dMAE,  ci_mae(1),  ci_mae(2)];
    Boot_dRMSE(pi, :) = [pt_dRMSE, ci_rmse(1), ci_rmse(2)];
    Boot_dF1(pi, :)   = [pt_dF1,   ci_f1(1),   ci_f1(2)];
    Boot_dAUC(pi, :)  = [pt_dAUC,  ci_auc(1),  ci_auc(2)];

    fprintf('%4.1f | %+.3f [%+.3f, %+.3f] | %+.3f [%+.3f, %+.3f] | %+.3f [%+.3f, %+.3f] | %+.3f [%+.3f, %+.3f]\n', ...
        p_grid(pi), ...
        Boot_dMAE(pi, 1),  Boot_dMAE(pi, 2),  Boot_dMAE(pi, 3), ...
        Boot_dRMSE(pi, 1), Boot_dRMSE(pi, 2), Boot_dRMSE(pi, 3), ...
        Boot_dF1(pi, 1),   Boot_dF1(pi, 2),   Boot_dF1(pi, 3), ...
        Boot_dAUC(pi, 1),  Boot_dAUC(pi, 2),  Boot_dAUC(pi, 3));
end

%% Fault magnitude sweep
fprintf('\n--- Fault Magnitude Sweep (Test 151:2000, p = 0.6, 5 seeds) ---\n');
n_d = numel(Delta_grid);
D_mae  = zeros(n_d, n_methods, n_seeds);
D_rmse = zeros(n_d, n_methods, n_seeds);
D_f1   = zeros(n_d, n_methods, n_seeds);
D_auc  = zeros(n_d, n_methods, n_seeds);

for di = 1:n_d
    dval = Delta_grid(di);
    if abs(dval - Delta_default) < 1e-12
        D_mae(di, :, :)  = M_mae(pi_nom, :, :);
        D_rmse(di, :, :) = M_rmse(pi_nom, :, :);
        D_f1(di, :, :)   = M_f1(pi_nom, :, :);
        D_auc(di, :, :)  = M_auc(pi_nom, :, :);
    else
        for si = 1:n_seeds
            snaps = generate_snapshots(speed_ms, test_rows, p_tune, dval, fault_rate, seeds(si));
            [res, ~] = evaluate_all_methods(snaps, W, L, k_nn, mu_sens, sd_sens, ...
                lam_tik, lam_ht, T_irls, eps_reg, kz_b1, tau_b2, kappa_abl, kappa_ht, ...
                false, v_cong, test_day_ids, n_days);
            for mi = 1:n_methods
                D_mae(di, mi, si)  = res(mi).mae;
                D_rmse(di, mi, si) = res(mi).rmse;
                D_f1(di, mi, si)   = res(mi).f1;
                D_auc(di, mi, si)  = res(mi).auc;
            end
        end
    end
    fprintf('Delta=%2.0f m/s | MAE(m/s): kNN=%.3f Tik=%.3f HT=%.3f | F1: kNN=%.3f TikRaw=%.3f TikMAD=%.3f HT=%.3f | AUC: kNN=%.3f Tik=%.3f HT=%.3f\n', ...
        dval, ...
        mean(D_mae(di, 1, :)), mean(D_mae(di, 2, :)), mean(D_mae(di, 4, :)), ...
        mean(D_f1(di, 1, :)),  mean(D_f1(di, 2, :)),  mean(D_f1(di, 3, :)), mean(D_f1(di, 4, :)), ...
        mean(D_auc(di, 1, :)), mean(D_auc(di, 2, :)), mean(D_auc(di, 4, :)));
end

%% Lambda sensitivity sweep
fprintf('\n--- Lambda Sensitivity Sweep (Test 151:2000, p = 0.6, Delta = 10 m/s, 5 seeds) ---\n');
n_lam = numel(lambda_grid);
L_mae_tik  = zeros(n_lam, n_seeds);
L_rmse_tik = zeros(n_lam, n_seeds);
L_auc_tik  = zeros(n_lam, n_seeds);
L_mae_ht   = zeros(n_lam, n_seeds);
L_rmse_ht  = zeros(n_lam, n_seeds);
L_auc_ht   = zeros(n_lam, n_seeds);

for si = 1:n_seeds
    snaps = generate_snapshots(speed_ms, test_rows, p_tune, Delta_default, fault_rate, seeds(si));
    for li = 1:n_lam
        lam = lambda_grid(li);
        [L_mae_tik(li, si), L_rmse_tik(li, si), L_auc_tik(li, si)] = ...
            eval_recon_auc(snaps, @(y, obs) solve_tikhonov(y, obs, L, lam, eps_reg), false);
        [L_mae_ht(li, si), L_rmse_ht(li, si), L_auc_ht(li, si)] = ...
            eval_recon_auc(snaps, @(y, obs) solve_htgsp(y, obs, L, lam, T_irls, eps_reg), false);
    end
end

for li = 1:n_lam
    fprintf('lambda=%5.2f | Tik: MAE=%.3f RMSE=%.3f AUC=%.4f | HT-GSP: MAE=%.3f RMSE=%.3f AUC=%.4f\n', ...
        lambda_grid(li), ...
        mean(L_mae_tik(li, :)), mean(L_rmse_tik(li, :)), mean(L_auc_tik(li, :)), ...
        mean(L_mae_ht(li, :)),  mean(L_rmse_ht(li, :)),  mean(L_auc_ht(li, :)));
end

%% Save results
save(fullfile(res_dir, 'htgsp_results.mat'), 'p_grid', 'seeds', 'Delta_grid', 'lambda_grid', 'v_cong', ...
    'val_rows', 'test_rows', 'test_day_ids', 'day_labels', 'day_valid_n', 'day_cong_pct', 'cong_pct_total', ...
    'lam_tik', 'lam_ht', 'kz_b1', 'tau_b2', 'kappa_abl', 'kappa_ht', ...
    'method_names', 'n_comp', 'comp_sizes', 'isolated_nodes', ...
    'M_mae', 'M_rmse', 'M_mae_all', 'M_rmse_all', 'M_flt_mae', ...
    'M_cong_mae', 'M_cong_rmse', 'M_free_mae', 'M_free_rmse', ...
    'M_prec', 'M_rec', 'M_f1', 'M_auc', 'M_time', ...
    'Day_abs', 'Day_sq', 'Day_cnt', 'Day_tp', 'Day_fp', 'Day_fn', 'Day_auc_sum', 'Day_auc_cnt', ...
    'Boot_dMAE', 'Boot_dRMSE', 'Boot_dF1', 'Boot_dAUC', ...
    'D_mae', 'D_rmse', 'D_f1', 'D_auc', ...
    'L_mae_tik', 'L_rmse_tik', 'L_auc_tik', 'L_mae_ht', 'L_rmse_ht', 'L_auc_ht');
fprintf('\nSaved full numeric results to htgsp_results.mat.\n');

%% Export figures
c_b1  = [0.45, 0.45, 0.45];
c_b2  = [0.85, 0.33, 0.10];
c_abl = [0.00, 0.45, 0.74];
c_ht  = [0.00, 0.62, 0.45];

% Fig 2: graph + GFT energy
[U_eig, D_eig] = eig(L);
[eigvals, ord_e] = sort(diag(D_eig), 'ascend');
U_eig = U_eig(:, ord_e);

gft_clean = zeros(N, 1);
gft_fault = zeros(N, 1);
rng(seeds(1), 'twister');
for idx_t = 1:numel(test_rows)
    x_raw = speed_ms(test_rows(idx_t), :)';
    val_m = x_raw > 0;
    x_fill = x_raw;
    x_fill(~val_m) = mean(x_raw(val_m));
    xc = x_fill - mean(x_fill);
    hc = U_eig' * xc;
    gft_clean = gft_clean + (hc.^2) / max(sum(hc.^2), 1e-12);

    yf = x_fill;
    vidx = find(val_m);
    nf = max(1, round(fault_rate * numel(vidx)));
    fs = vidx(randperm(numel(vidx), nf));
    yf(fs) = yf(fs) + (2 * (rand(nf, 1) > 0.5) - 1) * Delta_default;
    yc = yf - mean(yf);
    hf = U_eig' * yc;
    gft_fault = gft_fault + (hf.^2) / max(sum(hf.^2), 1e-12);
end
gft_clean = gft_clean / numel(test_rows);
gft_fault = gft_fault / numel(test_rows);
cum_clean = cumsum(gft_clean);
cum_fault = cumsum(gft_fault);
idx_l1 = find(eigvals <= 1.0, 1, 'last');
idx_l2 = find(eigvals <= 2.0, 1, 'last');
fprintf('GFT cumulative clean energy (151:2000): lambda<=1: %.1f%%, lambda<=2: %.1f%% (faulty: %.1f%%, %.1f%%).\n', ...
    100 * cum_clean(idx_l1), 100 * cum_clean(idx_l2), 100 * cum_fault(idx_l1), 100 * cum_fault(idx_l2));

snap_viz = speed_ms(test_rows(1), :)';
snap_viz(snap_viz == 0) = mean(snap_viz(snap_viz > 0));

fig2 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 3.48, 2.02], 'Color', 'w');

ax2a = axes(fig2, 'Units', 'inches', 'Position', [0.04, 0.50, 1.40, 1.32]);
rng(11, 'twister');
hG = plot(ax2a, G, 'Layout', 'force', 'NodeCData', snap_viz, ...
    'MarkerSize', 2.8, 'EdgeColor', [0.72, 0.72, 0.72], 'EdgeAlpha', 0.45, 'NodeLabel', {});
hold(ax2a, 'on');
if ~isempty(isolated_nodes)
    highlight(hG, isolated_nodes, 'Marker', 's', 'MarkerSize', 5.5);
    text(ax2a, hG.XData(isolated_nodes), hG.YData(isolated_nodes) - 0.55, ...
        sprintf('Iso. (#%d)', isolated_nodes(1)), ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontName', 'Times New Roman', 'FontSize', 8, 'Color', [0.2, 0.2, 0.2]);
end
colormap(ax2a, parula);
axis(ax2a, 'off');
title(ax2a, sprintf('(a) METR-LA (N=%d)', N), ...
    'FontName', 'Times New Roman', 'FontSize', 8.5, 'FontWeight', 'bold');
cb2 = colorbar(ax2a, 'Location', 'southoutside');
cb2.Units = 'inches';
cb2.Position = [0.10, 0.34, 1.28, 0.09];
cb2.Label.String = 'Speed (m/s)';
cb2.Label.FontName = 'Times New Roman';
cb2.Label.FontSize = 8.5;
cb2.FontName = 'Times New Roman';
cb2.FontSize = 8;
ax2a.Position = [0.04, 0.50, 1.40, 1.32];

ax2b = axes(fig2, 'Units', 'inches', 'Position', [1.96, 0.42, 1.46, 1.38]);
plot(ax2b, eigvals, cum_clean * 100, '-', 'Color', c_ht, 'LineWidth', 1.5, 'DisplayName', 'Clean');
hold(ax2b, 'on');
plot(ax2b, eigvals, cum_fault * 100, '--', 'Color', c_b2, 'LineWidth', 1.5, 'DisplayName', 'Faulty');
grid(ax2b, 'on');
xlabel(ax2b, 'Eigenvalue \lambda_k', 'FontName', 'Times New Roman', 'FontSize', 8.5);
ylabel(ax2b, 'Cum. Energy (%)', 'FontName', 'Times New Roman', 'FontSize', 8.5);
title(ax2b, '(b) GFT Energy', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'FontWeight', 'bold');
lg2 = legend(ax2b, 'Location', 'southeast', 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');
lg2.ItemTokenSize = [12, 8];
xlim(ax2b, [0, max(eigvals) * 1.02]);
ylim(ax2b, [0, 102]);
xticks(ax2b, [0, 2, 4, 6]);
yticks(ax2b, [0, 25, 50, 75, 100]);
set(ax2b, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

exportgraphics(fig2, fullfile(fig_dir, 'Fig2_GFT_Graph.png'), 'Resolution', 300);
close(fig2);

% Fig 3: metrics vs p
fig3 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 3.48, 2.78], 'Color', 'w');
tlo3 = tiledlayout(fig3, 2, 2, 'TileSpacing', 'tight', 'Padding', 'tight');

ax3a = nexttile(tlo3, 1); hold(ax3a, 'on'); grid(ax3a, 'on');
plot_errbar_split(ax3a, p_grid, squeeze(M_mae(:, 1, :)), ':^',  '^', c_b1,  'B1: k-NN + z');
plot_errbar_split(ax3a, p_grid, squeeze(M_mae(:, 2, :)), '--s', 's', c_abl, 'Tik. (Q=I)');
plot_errbar_split(ax3a, p_grid, squeeze(M_mae(:, 4, :)), '-o',  'o', c_ht,  'HT-GSP');
xline(ax3a, 0.9, ':', 'Color', [0.35, 0.35, 0.35], 'LineWidth', 0.9, 'HandleVisibility', 'off');
y_lo_a = min(mean(M_mae(:, [1, 2, 4], :), 3), [], 'all');
y_hi_a = max(mean(M_mae(:, [1, 2, 4], :), 3), [], 'all');
ylim(ax3a, [max(0.7, y_lo_a - 0.30), y_hi_a + 0.55]);
yl_a = ylim(ax3a);
text(ax3a, 0.85, yl_a(2) - 0.06 * diff(yl_a), 'Unobs.', 'HorizontalAlignment', 'right', ...
    'VerticalAlignment', 'top', 'FontSize', 8, 'Color', [0.3, 0.3, 0.3], 'FontName', 'Times New Roman');
text(ax3a, 0.93, yl_a(2) - 0.06 * diff(yl_a), 'All', 'HorizontalAlignment', 'left', ...
    'VerticalAlignment', 'top', 'FontSize', 8, 'Color', [0.3, 0.3, 0.3], 'FontName', 'Times New Roman');
ylabel(ax3a, 'MAE (m/s)', 'FontSize', 8.5);
title(ax3a, '(a) MAE vs. p', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax3a, p_grid); xticklabels(ax3a, {}); xlim(ax3a, [0.15, 1.07]);
set(ax3a, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax3b = nexttile(tlo3, 2); hold(ax3b, 'on'); grid(ax3b, 'on');
plot_errbar_split(ax3b, p_grid, squeeze(M_rmse(:, 1, :)), ':^',  '^', c_b1,  'B1: k-NN + z');
plot_errbar_split(ax3b, p_grid, squeeze(M_rmse(:, 2, :)), '--s', 's', c_abl, 'Tik. (Q=I)');
plot_errbar_split(ax3b, p_grid, squeeze(M_rmse(:, 4, :)), '-o',  'o', c_ht,  'HT-GSP');
xline(ax3b, 0.9, ':', 'Color', [0.35, 0.35, 0.35], 'LineWidth', 0.9, 'HandleVisibility', 'off');
y_lo_b = min(mean(M_rmse(:, [1, 2, 4], :), 3), [], 'all');
y_hi_b = max(mean(M_rmse(:, [1, 2, 4], :), 3), [], 'all');
ylim(ax3b, [y_lo_b - 0.25, y_hi_b + 0.55]);
yl_b = ylim(ax3b);
text(ax3b, 0.85, yl_b(2) - 0.06 * diff(yl_b), 'Unobs.', 'HorizontalAlignment', 'right', ...
    'VerticalAlignment', 'top', 'FontSize', 8, 'Color', [0.3, 0.3, 0.3], 'FontName', 'Times New Roman');
text(ax3b, 0.93, yl_b(2) - 0.06 * diff(yl_b), 'All', 'HorizontalAlignment', 'left', ...
    'VerticalAlignment', 'top', 'FontSize', 8, 'Color', [0.3, 0.3, 0.3], 'FontName', 'Times New Roman');
ylabel(ax3b, 'RMSE (m/s)', 'FontSize', 8.5);
title(ax3b, '(b) RMSE vs. p', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax3b, p_grid); xticklabels(ax3b, {}); xlim(ax3b, [0.15, 1.07]);
set(ax3b, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax3c = nexttile(tlo3, 3); hold(ax3c, 'on'); grid(ax3c, 'on');
plot_errbar(ax3c, p_grid, squeeze(M_f1(:, 1, :)), ':^',  c_b1,  'B1: k-NN + z');
plot_errbar(ax3c, p_grid, squeeze(M_f1(:, 2, :)), '-.d', c_b2,  'B2: Tik. + raw');
plot_errbar(ax3c, p_grid, squeeze(M_f1(:, 3, :)), '--s', c_abl, 'Abl.: Tik. + MAD');
plot_errbar(ax3c, p_grid, squeeze(M_f1(:, 4, :)), '-o',  c_ht,  'HT-GSP (Prop.)');
y_lo_c = min(mean(M_f1, 3), [], 'all');
y_hi_c = max(mean(M_f1, 3), [], 'all');
ylim(ax3c, [y_lo_c - 0.02, y_hi_c + 0.02]);
ylabel(ax3c, 'F1 Score', 'FontSize', 8.5);
xlabel(ax3c, 'Observation Share p', 'FontSize', 8.5);
title(ax3c, '(c) Detection F1', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax3c, p_grid); xlim(ax3c, [0.15, 1.07]);
set(ax3c, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax3d = nexttile(tlo3, 4); hold(ax3d, 'on'); grid(ax3d, 'on');
plot_errbar(ax3d, p_grid, squeeze(M_auc(:, 1, :)), ':^',  c_b1,  'B1');
plot_errbar(ax3d, p_grid, squeeze(M_auc(:, 3, :)), '--s', c_abl, 'Tik.');
plot_errbar(ax3d, p_grid, squeeze(M_auc(:, 4, :)), '-o',  c_ht,  'HT-GSP');
y_lo_d = min(mean(M_auc(:, [1, 3, 4], :), 3), [], 'all');
y_hi_d = max(mean(M_auc(:, [1, 3, 4], :), 3), [], 'all');
ylim(ax3d, [y_lo_d - 0.008, y_hi_d + 0.008]);
ylabel(ax3d, 'ROC-AUC', 'FontSize', 8.5);
xlabel(ax3d, 'Observation Share p', 'FontSize', 8.5);
title(ax3d, '(d) ROC-AUC', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax3d, p_grid); xlim(ax3d, [0.15, 1.07]);
set(ax3d, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

lg3 = legend(ax3c, 'Orientation', 'horizontal', 'NumColumns', 2, ...
    'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'off');
lg3.ItemTokenSize = [14, 8];
lg3.Layout.Tile = 'south';

exportgraphics(fig3, fullfile(fig_dir, 'Fig3_Error_vs_Obs.png'), 'Resolution', 300);
close(fig3);

% Fig 4: Delta and lambda sweeps
fig4 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 3.48, 3.00], 'Color', 'w');
tlo4 = tiledlayout(fig4, 2, 2, 'TileSpacing', 'tight', 'Padding', 'tight');

ax4a = nexttile(tlo4, 1); hold(ax4a, 'on'); grid(ax4a, 'on');
plot_errbar(ax4a, Delta_grid, squeeze(D_mae(:, 1, :)), ':^',  c_b1,  'B1');
plot_errbar(ax4a, Delta_grid, squeeze(D_mae(:, 2, :)), '--s', c_abl, 'Tik.');
plot_errbar(ax4a, Delta_grid, squeeze(D_mae(:, 4, :)), '-o',  c_ht,  'HT-GSP');
xlabel(ax4a, 'Fault \Delta (m/s)', 'FontSize', 8.5);
ylabel(ax4a, 'MAE (m/s)', 'FontSize', 8.5);
title(ax4a, '(a) MAE vs. \Delta', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax4a, [4, 8, 12, 15]); xlim(ax4a, [3.2, 15.8]); ylim(ax4a, [2.80, 3.50]);
set(ax4a, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax4b = nexttile(tlo4, 2); hold(ax4b, 'on'); grid(ax4b, 'on');
plot_errbar(ax4b, Delta_grid, squeeze(D_f1(:, 1, :)), ':^',  c_b1,  'B1: k-NN + z');
plot_errbar(ax4b, Delta_grid, squeeze(D_f1(:, 2, :)), '-.d', c_b2,  'B2: Tik. + raw');
plot_errbar(ax4b, Delta_grid, squeeze(D_f1(:, 3, :)), '--s', c_abl, 'Abl.: Tik. + MAD');
plot_errbar(ax4b, Delta_grid, squeeze(D_f1(:, 4, :)), '-o',  c_ht,  'HT-GSP (Prop.)');
xlabel(ax4b, 'Fault \Delta (m/s)', 'FontSize', 8.5);
ylabel(ax4b, 'F1 Score', 'FontSize', 8.5);
title(ax4b, '(b) F1 vs. \Delta', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax4b, [4, 8, 12, 15]); xlim(ax4b, [3.2, 15.8]); ylim(ax4b, [0.10, 0.76]);
set(ax4b, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax4c = nexttile(tlo4, 3); hold(ax4c, 'on'); grid(ax4c, 'on');
plot_errbar(ax4c, lambda_grid, L_mae_tik, '--s', c_abl, 'Tik.');
plot_errbar(ax4c, lambda_grid, L_mae_ht,  '-o',  c_ht,  'HT-GSP');
xline(ax4c, lam_ht, ':', 'Color', c_ht, 'LineWidth', 1.1, 'HandleVisibility', 'off');
set(ax4c, 'XScale', 'log');
ylim(ax4c, [2.80, 3.28]);
text(ax4c, 1.18, 3.23, '\lambda*=1', 'FontName', 'Times New Roman', 'FontSize', 8, 'Color', c_ht, 'VerticalAlignment', 'top');
xlabel(ax4c, 'Regularization \lambda', 'FontSize', 8.5);
ylabel(ax4c, 'MAE (m/s)', 'FontSize', 8.5);
title(ax4c, '(c) MAE vs. \lambda', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax4c, [0.1, 1, 10]); xticklabels(ax4c, {'0.1', '1', '10'});
xlim(ax4c, [0.04, 13]);
set(ax4c, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax4d = nexttile(tlo4, 4); hold(ax4d, 'on'); grid(ax4d, 'on');
plot_errbar(ax4d, lambda_grid, L_auc_tik, '--s', c_abl, 'Tik.');
plot_errbar(ax4d, lambda_grid, L_auc_ht,  '-o',  c_ht,  'HT-GSP');
xline(ax4d, lam_ht, ':', 'Color', c_ht, 'LineWidth', 1.1, 'HandleVisibility', 'off');
set(ax4d, 'XScale', 'log');
ylim(ax4d, [0.850, 0.906]);
text(ax4d, 1.18, 0.854, '\lambda*=1', 'FontName', 'Times New Roman', 'FontSize', 8, 'Color', c_ht, 'VerticalAlignment', 'bottom');
xlabel(ax4d, 'Regularization \lambda', 'FontSize', 8.5);
ylabel(ax4d, 'ROC-AUC', 'FontSize', 8.5);
title(ax4d, '(d) AUC vs. \lambda', 'FontSize', 8.5, 'FontWeight', 'bold');
xticks(ax4d, [0.1, 1, 10]); xticklabels(ax4d, {'0.1', '1', '10'});
xlim(ax4d, [0.04, 13]);
set(ax4d, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

lg4 = legend(ax4b, 'Orientation', 'horizontal', 'NumColumns', 2, ...
    'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'off');
lg4.ItemTokenSize = [14, 8];
lg4.Layout.Tile = 'south';

exportgraphics(fig4, fullfile(fig_dir, 'Fig4_Fault_Lambda.png'), 'Resolution', 300);
close(fig4);

% Fig 5: regime diagnostic
ff_vals = [mean(M_free_mae(pi_nom, 2, :)),  mean(M_free_mae(pi_nom, 4, :)); ...
           mean(M_free_rmse(pi_nom, 2, :)), mean(M_free_rmse(pi_nom, 4, :))];
cg_vals = [mean(M_cong_mae(pi_nom, 2, :)),  mean(M_cong_mae(pi_nom, 4, :)); ...
           mean(M_cong_rmse(pi_nom, 2, :)), mean(M_cong_rmse(pi_nom, 4, :))];

fig5 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 3.5, 2.55], 'Color', 'w');
tlo5 = tiledlayout(fig5, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax5a = nexttile(tlo5, 1); hold(ax5a, 'on'); grid(ax5a, 'on');
b5a = bar(ax5a, ff_vals, 'grouped');
b5a(1).FaceColor = c_abl; b5a(1).EdgeColor = 'none';
b5a(2).FaceColor = c_ht;  b5a(2).EdgeColor = 'none';
for k = 1:2
    xt = b5a(k).XEndPoints;
    yt = b5a(k).YEndPoints;
    for j = 1:numel(xt)
        text(ax5a, xt(j), yt(j) + 0.08, sprintf('%.2f', yt(j)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'FontName', 'Times New Roman', 'FontSize', 8);
    end
end
xticks(ax5a, [1, 2]); xticklabels(ax5a, {'MAE', 'RMSE'});
ylabel(ax5a, 'Error (m/s)', 'FontSize', 8.5);
ylim(ax5a, [0, max(ff_vals(:)) * 1.25]);
title(ax5a, sprintf('(a) Free-Flow (%.1f%%)', 100 - cong_pct_total), 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax5a, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

ax5b = nexttile(tlo5, 2); hold(ax5b, 'on'); grid(ax5b, 'on');
b5b = bar(ax5b, cg_vals, 'grouped');
b5b(1).FaceColor = c_abl; b5b(1).EdgeColor = 'none';
b5b(2).FaceColor = c_ht;  b5b(2).EdgeColor = 'none';
for k = 1:2
    xt = b5b(k).XEndPoints;
    yt = b5b(k).YEndPoints;
    for j = 1:numel(xt)
        text(ax5b, xt(j), yt(j) + 0.25, sprintf('%.2f', yt(j)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'FontName', 'Times New Roman', 'FontSize', 8);
    end
end
xticks(ax5b, [1, 2]); xticklabels(ax5b, {'MAE', 'RMSE'});
ylim(ax5b, [0, max(cg_vals(:)) * 1.25]);
title(ax5b, sprintf('(b) Congested (%.1f%%)', cong_pct_total), 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax5b, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on');

lg5 = legend(ax5a, {'Tikhonov (Q=I)', 'HT-GSP'}, 'Orientation', 'horizontal', 'FontSize', 8, 'Box', 'off');
lg5.Layout.Tile = 'south';
title(tlo5, 'Diagnostic by True-Speed Regime (p=0.6, 20 m/s Split)', ...
    'FontName', 'Times New Roman', 'FontSize', 8.5, 'FontWeight', 'bold');

exportgraphics(fig5, fullfile(fig_dir, 'Fig5_Regime_Diag.png'), 'Resolution', 300);
close(fig5);

fprintf('Exported 300-DPI IEEE figures: Fig2_GFT_Graph.png, Fig3_Error_vs_Obs.png, Fig4_Fault_Lambda.png, Fig5_Regime_Diag.png\n');
fprintf('=== Experiment Complete ===\n');

%% Helper functions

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

function x_rec = solve_knn(y, obs, W, k)
    N = numel(y);
    x_rec = zeros(N, 1);
    y_bar = mean(y(obs));
    x_rec(obs) = y(obs);
    unobs_idx = find(~obs);
    obs_idx = find(obs);
    y_obs = y(obs_idx);

    for ii = 1:numel(unobs_idx)
        u = unobs_idx(ii);
        w_row = W(u, obs_idx);
        nz = find(w_row > 0);
        if isempty(nz)
            x_rec(u) = y_bar;
        else
            if numel(nz) > k
                [~, ord] = sort(w_row(nz), 'descend');
                sel = nz(ord(1:k));
            else
                sel = nz;
            end
            w_sel = w_row(sel);
            x_rec(u) = (w_sel * y_obs(sel)) / sum(w_sel);
        end
    end
end

function x_rec = solve_tikhonov(y, obs, L, lambda, eps_reg)
    N = numel(y);
    m = double(obs);
    y_bar = (m' * y) / sum(m);
    y_tilde = zeros(N, 1);
    y_tilde(obs) = y(obs) - y_bar;

    A = lambda * L;
    A(1:N+1:end) = A(1:N+1:end) + (m + eps_reg)';
    x_tilde = A \ y_tilde;
    x_rec = x_tilde + y_bar;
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

function [mae_val, rmse_val, auc_val] = eval_recon_auc(snaps, solver_fn, score_all_only)
    n_snaps = numel(snaps);
    sum_abs = 0; sum_sq = 0; cnt = 0;
    aucs = zeros(n_snaps, 1);

    for i = 1:n_snaps
        s = snaps(i);
        x_rec = solver_fn(s.y, s.obs);
        if score_all_only
            eval_m = s.valid;
        else
            eval_m = s.valid & ~s.obs;
        end
        e = x_rec(eval_m) - s.x_true(eval_m);
        sum_abs = sum_abs + sum(abs(e));
        sum_sq  = sum_sq  + sum(e.^2);
        cnt     = cnt     + numel(e);

        r_obs = abs(s.y(s.obs) - x_rec(s.obs));
        aucs(i) = calc_roc_auc(s.is_fault(s.obs), r_obs);
    end
    mae_val  = sum_abs / cnt;
    rmse_val = sqrt(sum_sq / cnt);
    auc_val  = mean(aucs, 'omitnan');
end

function best_kz = tune_zscore_thresh(snaps, mu_sens, sd_sens, kz_grid)
    n_snaps = numel(snaps);
    z_cell = cell(n_snaps, 1);
    gt_cell = cell(n_snaps, 1);
    for i = 1:n_snaps
        obs = snaps(i).obs;
        z_cell{i} = abs(snaps(i).y(obs) - mu_sens(obs)) ./ sd_sens(obs);
        gt_cell{i} = snaps(i).is_fault(obs);
    end
    best_f1 = -1;
    best_kz = kz_grid(1);
    for ki = 1:numel(kz_grid)
        kz = kz_grid(ki);
        tp = 0; fp = 0; fn = 0;
        for i = 1:n_snaps
            pred = z_cell{i} > kz;
            gt = gt_cell{i};
            tp = tp + sum(pred & gt);
            fp = fp + sum(pred & ~gt);
            fn = fn + sum(~pred & gt);
        end
        [~, ~, f1] = calc_prf1(tp, fp, fn);
        if f1 > best_f1
            best_f1 = f1;
            best_kz = kz;
        end
    end
end

function [best_tau, best_kappa] = tune_residual_thresh(snaps, solver_fn, tau_grid, kappa_grid)
    n_snaps = numel(snaps);
    r_cell = cell(n_snaps, 1);
    gt_cell = cell(n_snaps, 1);
    med_r = zeros(n_snaps, 1);
    mad_r = zeros(n_snaps, 1);

    for i = 1:n_snaps
        s = snaps(i);
        x_rec = solver_fn(s.y, s.obs);
        r = abs(s.y(s.obs) - x_rec(s.obs));
        r_cell{i} = r;
        gt_cell{i} = s.is_fault(s.obs);
        med_r(i) = median(r);
        mad_r(i) = calc_mad(r);
    end

    best_f1_raw = -1;
    best_tau = tau_grid(1);
    for ti = 1:numel(tau_grid)
        tau = tau_grid(ti);
        tp = 0; fp = 0; fn = 0;
        for i = 1:n_snaps
            pred = r_cell{i} > tau;
            gt = gt_cell{i};
            tp = tp + sum(pred & gt);
            fp = fp + sum(pred & ~gt);
            fn = fn + sum(~pred & gt);
        end
        [~, ~, f1] = calc_prf1(tp, fp, fn);
        if f1 > best_f1_raw
            best_f1_raw = f1;
            best_tau = tau;
        end
    end

    best_f1_mad = -1;
    best_kappa = kappa_grid(1);
    for ki = 1:numel(kappa_grid)
        kap = kappa_grid(ki);
        tp = 0; fp = 0; fn = 0;
        for i = 1:n_snaps
            tau = med_r(i) + kap * 1.4826 * mad_r(i);
            pred = r_cell{i} > tau;
            gt = gt_cell{i};
            tp = tp + sum(pred & gt);
            fp = fp + sum(pred & ~gt);
            fn = fn + sum(~pred & gt);
        end
        [~, ~, f1] = calc_prf1(tp, fp, fn);
        if f1 > best_f1_mad
            best_f1_mad = f1;
            best_kappa = kap;
        end
    end
end

function [res, dstat] = evaluate_all_methods(snaps, W, L, k_nn, mu_sens, sd_sens, ...
    lam_tik, lam_ht, T_irls, eps_reg, kz_b1, tau_b2, kappa_abl, kappa_ht, ...
    score_all_only, v_cong, day_ids, n_days)

    n_snaps = numel(snaps);
    tmpl = struct('mae', 0, 'rmse', 0, 'mae_all', 0, 'rmse_all', 0, 'flt_mae', 0, ...
                  'cong_mae', 0, 'cong_rmse', 0, 'free_mae', 0, 'free_rmse', 0, ...
                  'prec', 0, 'rec', 0, 'f1', 0, 'auc', 0, 'ms_per_snap', 0);
    res = repmat(tmpl, 4, 1);

    s_abs = zeros(4, 1); s_sq = zeros(4, 1); s_cnt = zeros(4, 1);
    a_abs = zeros(4, 1); a_sq = zeros(4, 1); a_cnt = zeros(4, 1);
    f_abs = zeros(4, 1); f_cnt = zeros(4, 1);
    c_abs = zeros(4, 1); c_sq = zeros(4, 1); c_cnt = zeros(4, 1);
    ff_abs = zeros(4, 1); ff_sq = zeros(4, 1); ff_cnt = zeros(4, 1);
    tp = zeros(4, 1); fp = zeros(4, 1); fn = zeros(4, 1);
    aucs = zeros(4, n_snaps);
    t_sec = zeros(4, 1);

    d_abs = zeros(4, n_days); d_sq = zeros(4, n_days); d_cnt = zeros(4, n_days);
    d_tp  = zeros(4, n_days); d_fp = zeros(4, n_days); d_fn  = zeros(4, n_days);
    d_auc_sum = zeros(4, n_days); d_auc_cnt = zeros(4, n_days);

    for i = 1:n_snaps
        s = snaps(i);
        d = day_ids(i);
        obs = s.obs;
        gt = s.is_fault(obs);
        if score_all_only
            eval_m = s.valid;
        else
            eval_m = s.valid & ~obs;
        end
        flt_m = obs & s.is_fault;
        cong_m = eval_m & (s.x_true < v_cong);
        free_m = eval_m & (s.x_true >= v_cong);

        t0 = tic;
        x1 = solve_knn(s.y, obs, W, k_nn);
        z1 = abs(s.y(obs) - mu_sens(obs)) ./ sd_sens(obs);
        p1 = z1 > kz_b1;
        t_sec(1) = t_sec(1) + toc(t0);

        t0 = tic;
        x2 = solve_tikhonov(s.y, obs, L, lam_tik, eps_reg);
        r2 = abs(s.y(obs) - x2(obs));
        t_tik_core = toc(t0);

        t0 = tic;
        p2 = r2 > tau_b2;
        t_sec(2) = t_sec(2) + t_tik_core + toc(t0);

        t0 = tic;
        tau3 = median(r2) + kappa_abl * 1.4826 * calc_mad(r2);
        p3 = r2 > tau3;
        t_sec(3) = t_sec(3) + t_tik_core + toc(t0);

        t0 = tic;
        x4 = solve_htgsp(s.y, obs, L, lam_ht, T_irls, eps_reg);
        r4 = abs(s.y(obs) - x4(obs));
        tau4 = median(r4) + kappa_ht * 1.4826 * calc_mad(r4);
        p4 = r4 > tau4;
        t_sec(4) = t_sec(4) + toc(t0);

        xs = {x1, x2, x2, x4};
        scores = {z1, r2, r2, r4};
        preds = {p1, p2, p3, p4};

        for mi = 1:4
            xm = xs{mi};
            e = xm(eval_m) - s.x_true(eval_m);
            s_abs(mi) = s_abs(mi) + sum(abs(e));
            s_sq(mi)  = s_sq(mi)  + sum(e.^2);
            s_cnt(mi) = s_cnt(mi) + numel(e);

            ea = xm(s.valid) - s.x_true(s.valid);
            a_abs(mi) = a_abs(mi) + sum(abs(ea));
            a_sq(mi)  = a_sq(mi)  + sum(ea.^2);
            a_cnt(mi) = a_cnt(mi) + numel(ea);

            ef = xm(flt_m) - s.x_true(flt_m);
            f_abs(mi) = f_abs(mi) + sum(abs(ef));
            f_cnt(mi) = f_cnt(mi) + numel(ef);

            ec = xm(cong_m) - s.x_true(cong_m);
            c_abs(mi) = c_abs(mi) + sum(abs(ec));
            c_sq(mi)  = c_sq(mi)  + sum(ec.^2);
            c_cnt(mi) = c_cnt(mi) + numel(ec);

            eff = xm(free_m) - s.x_true(free_m);
            ff_abs(mi) = ff_abs(mi) + sum(abs(eff));
            ff_sq(mi)  = ff_sq(mi)  + sum(eff.^2);
            ff_cnt(mi) = ff_cnt(mi) + numel(eff);

            pr = preds{mi};
            tp_i = sum(pr & gt);
            fp_i = sum(pr & ~gt);
            fn_i = sum(~pr & gt);
            tp(mi) = tp(mi) + tp_i;
            fp(mi) = fp(mi) + fp_i;
            fn(mi) = fn(mi) + fn_i;
            auc_i = calc_roc_auc(gt, scores{mi});
            aucs(mi, i) = auc_i;

            d_abs(mi, d) = d_abs(mi, d) + sum(abs(e));
            d_sq(mi, d)  = d_sq(mi, d)  + sum(e.^2);
            d_cnt(mi, d) = d_cnt(mi, d) + numel(e);
            d_tp(mi, d)  = d_tp(mi, d)  + tp_i;
            d_fp(mi, d)  = d_fp(mi, d)  + fp_i;
            d_fn(mi, d)  = d_fn(mi, d)  + fn_i;
            if ~isnan(auc_i)
                d_auc_sum(mi, d) = d_auc_sum(mi, d) + auc_i;
                d_auc_cnt(mi, d) = d_auc_cnt(mi, d) + 1;
            end
        end
    end

    for mi = 1:4
        res(mi).mae         = s_abs(mi) / s_cnt(mi);
        res(mi).rmse        = sqrt(s_sq(mi) / s_cnt(mi));
        res(mi).mae_all     = a_abs(mi) / a_cnt(mi);
        res(mi).rmse_all    = sqrt(a_sq(mi) / a_cnt(mi));
        res(mi).flt_mae     = f_abs(mi) / f_cnt(mi);
        res(mi).cong_mae    = c_abs(mi) / max(c_cnt(mi), 1);
        res(mi).cong_rmse   = sqrt(c_sq(mi) / max(c_cnt(mi), 1));
        res(mi).free_mae    = ff_abs(mi) / max(ff_cnt(mi), 1);
        res(mi).free_rmse   = sqrt(ff_sq(mi) / max(ff_cnt(mi), 1));
        [res(mi).prec, res(mi).rec, res(mi).f1] = calc_prf1(tp(mi), fp(mi), fn(mi));
        res(mi).auc         = mean(aucs(mi, :), 'omitnan');
        res(mi).ms_per_snap = 1000 * t_sec(mi) / n_snaps;
    end

    dstat = struct('abs', d_abs, 'sq', d_sq, 'cnt', d_cnt, ...
                   'tp', d_tp, 'fp', d_fp, 'fn', d_fn, ...
                   'auc_sum', d_auc_sum, 'auc_cnt', d_auc_cnt);
end

function m = calc_mad(v)
    med = median(v);
    m = median(abs(v - med));
end

function [prec, rec, f1] = calc_prf1(tp, fp, fn)
    if (tp + fp) > 0, prec = tp / (tp + fp); else, prec = 0; end
    if (tp + fn) > 0, rec  = tp / (tp + fn); else, rec  = 0; end
    if (2 * tp + fp + fn) > 0, f1 = 2 * tp / (2 * tp + fp + fn); else, f1 = 0; end
end

function auc = calc_roc_auc(labels, scores)
    labels = logical(labels(:));
    scores = double(scores(:));
    n_pos = sum(labels);
    n_neg = sum(~labels);
    if n_pos == 0 || n_neg == 0
        auc = NaN;
        return;
    end
    [s_sorted, ord] = sort(scores, 'ascend');
    n = numel(scores);
    ranks = zeros(n, 1);
    i = 1;
    while i <= n
        j = i;
        while j < n && s_sorted(j + 1) == s_sorted(i)
            j = j + 1;
        end
        ranks(ord(i:j)) = 0.5 * (i + j);
        i = j + 1;
    end
    auc = (sum(ranks(labels)) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg);
end

function y = minmax_norm(x)
    rng_x = max(x) - min(x);
    if rng_x > 0
        y = (x - min(x)) / rng_x;
    else
        y = zeros(size(x));
    end
end

function plot_errbar(ax, x, data_mat, style, col, label_str)
    mu = mean(data_mat, 2);
    sd = std(data_mat, 0, 2);
    errorbar(ax, x(:), mu(:), sd(:), style, 'Color', col, 'LineWidth', 1.2, ...
        'MarkerSize', 3.5, 'MarkerFaceColor', col, 'CapSize', 2.5, 'DisplayName', label_str);
end

function ci = calc_ci95(v)
    vs = sort(v(:));
    B = numel(vs);
    ci = [vs(max(1, round(0.025 * B))), vs(min(B, round(0.975 * B)))];
end

function plot_errbar_split(ax, x, data_mat, style, marker_only, col, label_str)
    mu = mean(data_mat, 2);
    sd = std(data_mat, 0, 2);
    errorbar(ax, x(1:end-1)', mu(1:end-1), sd(1:end-1), style, 'Color', col, 'LineWidth', 1.2, ...
        'MarkerSize', 3.5, 'MarkerFaceColor', col, 'CapSize', 2.5, 'DisplayName', label_str);
    errorbar(ax, x(end), mu(end), sd(end), marker_only, 'LineStyle', 'none', 'Color', col, ...
        'LineWidth', 1.2, 'MarkerSize', 4.0, 'MarkerFaceColor', col, 'CapSize', 2.5, 'HandleVisibility', 'off');
end
