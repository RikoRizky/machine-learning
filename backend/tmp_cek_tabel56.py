import os
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, median_absolute_error
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from who_lms import (
    calculate_all_who_zscores,
    check_who_plausibility,
    evaluate_six_level_triage,
    normalize_gender
)


def fit_cal_table(train_df):
    """Fit CalTable OLS per jenis kelamin & bulan bulat 0-60 untuk WAZ & HAZ."""
    tbl = {}
    age_grid = np.arange(61)
    for jk in [0, 1]:
        m_bb = np.full(61, np.nan)
        s_bb = np.full(61, np.nan)
        m_tb = np.full(61, np.nan)
        s_tb = np.full(61, np.nan)
        sub_jk = train_df[train_df['JK'] == jk]
        for a in range(61):
            s = sub_jk[sub_jk['Umur_Round'] == a]
            if len(s) >= 2 and s['Z-score BB/U'].nunique() > 1 and s['Z-score TB/U'].nunique() > 1:
                lr_b = LinearRegression().fit(s[['Z-score BB/U']], s['Berat (kg)'])
                lr_t = LinearRegression().fit(s[['Z-score TB/U']], s['Tinggi (cm)'])
                m_bb[a], s_bb[a] = float(lr_b.intercept_), float(lr_b.coef_[0])
                m_tb[a], s_tb[a] = float(lr_t.intercept_), float(lr_t.coef_[0])
        for arr in (m_bb, s_bb, m_tb, s_tb):
            arr[:] = pd.Series(arr).interpolate(limit_direction='both').values
        tbl[jk] = (age_grid, m_bb, s_bb, m_tb, s_tb)
    return tbl


def predict_cal_table_hybrid(tbl, df_eval, rf_multi_preds):
    """Hibrida: CalTable WAZ & HAZ + Multi-Output RF WHZ."""
    out = np.zeros_like(rf_multi_preds, dtype=float)
    ages_val = np.clip(df_eval['Umur (bln)'].values, 0.0, 60.0)
    jks = df_eval['JK'].values
    bbs = df_eval['Berat (kg)'].values
    tbs = df_eval['Tinggi (cm)'].values
    for idx in range(len(df_eval)):
        grid, m_bb, s_bb, m_tb, s_tb = tbl[jks[idx]]
        a = ages_val[idx]
        mb = float(np.interp(a, grid, m_bb))
        sb = float(np.interp(a, grid, s_bb))
        mt = float(np.interp(a, grid, m_tb))
        st = float(np.interp(a, grid, s_tb))
        out[idx, 0] = (bbs[idx] - mb) / sb if sb > 0 else 0.0
        out[idx, 1] = (tbs[idx] - mt) / st if st > 0 else 0.0
        out[idx, 2] = rf_multi_preds[idx, 2]
    return out


def nadeau_bengio_r2(fold_r2_a, fold_r2_b, c_factor=0.45):
    """Uji-t berpasangan terkoreksi Nadeau-Bengio (5 fold, df=4, C=0.45)."""
    diffs = np.asarray(fold_r2_a, dtype=float) - np.asarray(fold_r2_b, dtype=float)
    mean_diff = float(np.mean(diffs))
    sample_var = float(np.var(diffs, ddof=1))
    corr_var = c_factor * sample_var
    t_nb = mean_diff / np.sqrt(corr_var) if corr_var > 0 else 0.0
    df_t = len(diffs) - 1
    p_val = float(2.0 * stats.t.sf(np.abs(t_nb), df=df_t))
    return mean_diff, t_nb, p_val


def main():
    print(f"Environment: Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

    df_raw = joblib.load(os.path.join(BASE_DIR, 'df_ml_multi_raw.pkl')).copy()
    df_clean_ref = joblib.load(os.path.join(BASE_DIR, 'df_ml_clean_full.pkl')).copy()

    # Preprocessing identik dengan retrain.py
    df_raw['Posyandu'] = df_raw['Posyandu'].fillna('Tidak Diketahui').replace('', 'Tidak Diketahui')
    tgl_p = pd.to_datetime(df_raw['Tgl Pendataan'])
    tgl_l = pd.to_datetime(df_raw['Tgl Lahir'])
    df_raw['Umur_Eksak'] = (tgl_p - tgl_l).dt.days / 30.4375
    df_raw['Umur_Round'] = np.clip(np.round(df_raw['Umur_Eksak']), 0, 60).astype(int)
    df_raw['Umur (bln)'] = df_raw['Umur_Eksak']

    for col in ['Berat (kg)', 'Tinggi (cm)', 'Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']:
        df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')

    df_raw['JK_str'] = df_raw['JK'].astype(str)
    df_raw['JK'] = df_raw['JK_str'].map({'M': 1, 'L': 1, 'F': 0, 'P': 0})
    df_raw['child_proxy'] = (
        df_raw['Tgl Lahir'].astype(str) + '_' +
        df_raw['JK_str'] + '_' +
        df_raw['Posyandu'].astype(str)
    )
    df_raw['year'] = tgl_p.dt.year

    # Gunakan clean_mask yang konsisten dengan df_ml_clean_full.pkl (n = 40.026)
    clean_mask = df_raw.index.isin(df_clean_ref.index)
    assert int(clean_mask.sum()) == 40026, f"Ekspektasi 40026, didapat {clean_mask.sum()}"
    assert len(df_raw) == 40071, f"Ekspektasi 40071, didapat {len(df_raw)}"

    fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
    target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

    # =========================================================================
    # 1. 5-FOLD GROUPKFOLD (n_bersih=40.026, n_mentah=40.071)
    # =========================================================================
    gkf = GroupKFold(n_splits=5)
    groups = df_raw['child_proxy'].values

    models_names = [
        'Single-Output RF (3x100)',
        'Multi-Output RF (1x100)',
        'Hibrida (CalTable + Multi-RF)',
        'WHO LMS (Umur Harian)'
    ]

    oof_clean = {m: np.zeros((len(df_raw), 3)) for m in models_names}
    oof_raw = {m: np.zeros((len(df_raw), 3)) for m in models_names}
    fold_clean_r2_means = {m: [] for m in models_names}

    for fold, (trn_idx, val_idx) in enumerate(gkf.split(df_raw, groups=groups)):
        trn_c = [i for i in trn_idx if clean_mask[i]]
        val_c = [i for i in val_idx if clean_mask[i]]

        tr_df = df_raw.iloc[trn_c]
        va_clean_df = df_raw.iloc[val_c]
        va_raw_df = df_raw.iloc[val_idx]

        X_tr, y_tr = tr_df[fitur_kolom], tr_df[target_kolom]
        X_va_clean, y_va_clean = va_clean_df[fitur_kolom], va_clean_df[target_kolom].values
        X_va_raw = va_raw_df[fitur_kolom]

        # 1) Single-Output RF (3x100)
        p_sr_raw = np.zeros((len(val_idx), 3))
        p_sr_clean = np.zeros((len(val_c), 3))
        for k in range(3):
            rf_s = RandomForestRegressor(
                n_estimators=100, max_depth=20, min_samples_leaf=2,
                random_state=42, n_jobs=-1
            )
            rf_s.fit(X_tr, y_tr.iloc[:, k])
            p_sr_raw[:, k] = rf_s.predict(X_va_raw)
            p_sr_clean[:, k] = rf_s.predict(X_va_clean)

        # 2) Multi-Output RF (1x100)
        rf_m = RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
        rf_m.fit(X_tr, y_tr)
        p_mr_raw = rf_m.predict(X_va_raw)
        p_mr_clean = rf_m.predict(X_va_clean)

        # 3) Hibrida (CalTable OLS + Multi-Output RF WHZ)
        cal_tbl = fit_cal_table(tr_df)
        p_hyb_raw = predict_cal_table_hybrid(cal_tbl, va_raw_df, p_mr_raw)
        p_hyb_clean = predict_cal_table_hybrid(cal_tbl, va_clean_df, p_mr_clean)

        # 4) WHO LMS (Umur Harian via calculate_all_who_zscores)
        p_who_raw = np.zeros((len(val_idx), 3))
        jks_r = va_raw_df['JK_str'].values
        ages_r = va_raw_df['Umur (bln)'].values
        bbs_r = va_raw_df['Berat (kg)'].values
        tbs_r = va_raw_df['Tinggi (cm)'].values
        is_clean_in_val = clean_mask[val_idx]
        for li in range(len(val_idx)):
            w_res = calculate_all_who_zscores(jks_r[li], ages_r[li], bbs_r[li], tbs_r[li])
            p_who_raw[li, 0] = w_res['waz']
            p_who_raw[li, 1] = w_res['haz']
            p_who_raw[li, 2] = w_res['whz']
        p_who_clean = p_who_raw[is_clean_in_val]

        preds_clean_fold = {
            'Single-Output RF (3x100)': p_sr_clean,
            'Multi-Output RF (1x100)': p_mr_clean,
            'Hibrida (CalTable + Multi-RF)': p_hyb_clean,
            'WHO LMS (Umur Harian)': p_who_clean
        }
        preds_raw_fold = {
            'Single-Output RF (3x100)': p_sr_raw,
            'Multi-Output RF (1x100)': p_mr_raw,
            'Hibrida (CalTable + Multi-RF)': p_hyb_raw,
            'WHO LMS (Umur Harian)': p_who_raw
        }

        for m in models_names:
            oof_clean[m][val_c] = preds_clean_fold[m]
            oof_raw[m][val_idx] = preds_raw_fold[m]
            r2_fold = r2_score(y_va_clean, preds_clean_fold[m], multioutput='raw_values')
            fold_clean_r2_means[m].append(float(np.mean(r2_fold)))

    clean_idx_all = np.where(clean_mask)[0]
    y_true_clean = df_raw.iloc[clean_idx_all][target_kolom].values
    y_true_raw = df_raw[target_kolom].values

    print("\n" + "=" * 116)
    print("1. HASIL 5-FOLD GROUPKFOLD (Bersih n=40.026 | Mentah n=40.071)")
    print("=" * 116)
    print(f"{'Model':<30} | {'Mean R² ± SD':<17} | {'OOF R²':<7} | {'WAZ R²':<7} | {'HAZ R²':<7} | {'WHZ R²':<7} | {'RMSE_B':<7} | {'MAE_B':<7} | {'RMSE_M':<7} | {'MedAE_M':<7}")
    print("-" * 116)

    for m in models_names:
        f_r2s = np.array(fold_clean_r2_means[m])
        mean_fold_r2 = float(np.mean(f_r2s))
        sd_fold_r2 = float(np.std(f_r2s, ddof=1))

        pc = oof_clean[m][clean_idx_all]
        pr = oof_raw[m]

        r2_vec = r2_score(y_true_clean, pc, multioutput='raw_values')
        oof_mean_r2 = float(np.mean(r2_vec))
        rmse_clean = float(np.sqrt(mean_squared_error(y_true_clean, pc)))
        mae_clean = float(mean_absolute_error(y_true_clean, pc))

        rmse_raw = float(np.sqrt(mean_squared_error(y_true_raw, pr)))
        medae_raw = float(median_absolute_error(y_true_raw, pr))

        print(
            f"{m:<30} | {mean_fold_r2:.4f} ± {sd_fold_r2:.4f} | {oof_mean_r2:<7.4f} | "
            f"{r2_vec[0]:<7.4f} | {r2_vec[1]:<7.4f} | {r2_vec[2]:<7.4f} | "
            f"{rmse_clean:<7.4f} | {mae_clean:<7.4f} | {rmse_raw:<7.4f} | {medae_raw:<7.4f}"
        )

    # =========================================================================
    # 2. TEMPORAL SPLIT (Latih 2021-2023 n=8.317, Uji 2024 n=31.709)
    # =========================================================================
    df_clean = df_raw[clean_mask].copy()
    train_temp = df_clean[df_clean['year'] <= 2023]
    test_temp = df_clean[df_clean['year'] == 2024]
    assert len(train_temp) == 8317
    assert len(test_temp) == 31709

    X_tr_t, y_tr_t = train_temp[fitur_kolom], train_temp[target_kolom]
    X_te_t, y_te_t = test_temp[fitur_kolom], test_temp[target_kolom].values

    # Single-Output RF
    p_sr_t = np.zeros((len(test_temp), 3))
    for k in range(3):
        rf_st = RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
        rf_st.fit(X_tr_t, y_tr_t.iloc[:, k])
        p_sr_t[:, k] = rf_st.predict(X_te_t)

    # Multi-Output RF & Hibrida (CalTable + Multi-Output RF)
    rf_mt = RandomForestRegressor(
        n_estimators=100, max_depth=20, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    rf_mt.fit(X_tr_t, y_tr_t)
    p_mr_t = rf_mt.predict(X_te_t)
    cal_t = fit_cal_table(train_temp)
    p_hyb_t = predict_cal_table_hybrid(cal_t, test_temp, p_mr_t)

    print("\n" + "=" * 94)
    print("2. HASIL TEMPORAL SPLIT (Latih 2021-2023 n=8.317 | Uji 2024 n=31.709)")
    print("=" * 94)
    print(f"{'Model':<32} | {'Mean R²':<8} | {'WAZ R²':<8} | {'HAZ R²':<8} | {'WHZ R²':<8} | {'RMSE':<8} | {'MAE':<8}")
    print("-" * 94)
    for m_name, p_t in [
        ('Single-Output RF (3x100)', p_sr_t),
        ('Hibrida (CalTable + Multi-RF)', p_hyb_t)
    ]:
        r2_t = r2_score(y_te_t, p_t, multioutput='raw_values')
        rmse_t = float(np.sqrt(mean_squared_error(y_te_t, p_t)))
        mae_t = float(mean_absolute_error(y_te_t, p_t))
        print(
            f"{m_name:<32} | {np.mean(r2_t):<8.4f} | {r2_t[0]:<8.4f} | {r2_t[1]:<8.4f} | "
            f"{r2_t[2]:<8.4f} | {rmse_t:<8.4f} | {mae_t:<8.4f}"
        )

    # =========================================================================
    # 3. UJI-T NADEAU-BENGIO (5 fold, df=4, C=0.45) PADA MEAN R² BERSIH
    # =========================================================================
    print("\n" + "=" * 94)
    print("3. UJI-T BERPASANGAN TERKOREKSI NADEAU-BENGIO (5 Fold, df=4, C=0.45)")
    print("=" * 94)
    who_r2s = fold_clean_r2_means['WHO LMS (Umur Harian)']
    hyb_r2s = fold_clean_r2_means['Hibrida (CalTable + Multi-RF)']
    mrf_r2s = fold_clean_r2_means['Multi-Output RF (1x100)']

    print(f"Per-fold Mean R² WHO LMS : {[round(x, 4) for x in who_r2s]}")
    print(f"Per-fold Mean R² Hibrida : {[round(x, 4) for x in hyb_r2s]}")
    print(f"Per-fold Mean R² Multi-RF: {[round(x, 4) for x in mrf_r2s]}")

    d1, t1, p1 = nadeau_bengio_r2(who_r2s, hyb_r2s, c_factor=0.45)
    d2, t2, p2 = nadeau_bengio_r2(who_r2s, mrf_r2s, c_factor=0.45)

    print(f"WHO LMS vs. Hibrida (CalTable + Multi-RF) -> delta Mean R² = {d1:.4f} | t_NB = {t1:.4f} | p-value = {p1:.6e} ({p1:.4f})")
    print(f"WHO LMS vs. Multi-Output RF               -> delta Mean R² = {d2:.4f} | t_NB = {t2:.4f} | p-value = {p2:.6e} ({p2:.4f})")

    # =========================================================================
    # 4. KASUS TINGKAT 2 TABEL 8: jk='P', umur=20, bb=6.8, tb=78.0
    # =========================================================================
    print("\n" + "=" * 94)
    print("4. VERIFIKASI KASUS TINGKAT 2 TABEL 8 (jk='P', umur=20, bb=6.8, tb=78.0)")
    print("=" * 94)
    jk_in, umur_in, bb_in, tb_in = 'P', 20, 6.8, 78.0
    who_z = calculate_all_who_zscores(jk_in, umur_in, bb_in, tb_in)

    model_rf = joblib.load(os.path.join(BASE_DIR, 'model_rf_multi.pkl'))
    _, _, model_jk = normalize_gender(jk_in)
    jk_enc = 1 if model_jk == 'M' else 0
    X_case = pd.DataFrame([[jk_enc, umur_in, bb_in, tb_in]], columns=fitur_kolom)
    rf_z = model_rf.predict(X_case)[0]

    is_anom, viol = check_who_plausibility(who_z['waz'], who_z['haz'], who_z['whz'], bb_in, tb_in, umur_in)
    triage_who = evaluate_six_level_triage(
        who_z['waz'], who_z['haz'], who_z['whz'], bb_in, tb_in, umur_in,
        is_anomaly=is_anom, violations=viol
    )
    triage_rf = evaluate_six_level_triage(
        float(rf_z[0]), float(rf_z[1]), float(rf_z[2]), bb_in, tb_in, umur_in
    )

    print(f"WHO LMS (calculate_all_who_zscores): WAZ = {who_z['waz']:.4f} | HAZ = {who_z['haz']:.4f} | WHZ = {who_z['whz']:.4f}")
    print(f"RF (model_rf_multi.pkl)            : WAZ = {rf_z[0]:.4f} | HAZ = {rf_z[1]:.4f} | WHZ = {rf_z[2]:.4f}")
    print(f"Triase WHO LMS                     : Level {triage_who['level']} - {triage_who['name']} ({triage_who['triage_flag']})")
    print(f"Triase RF Murni (tanpa SafeGuard)  : Level {triage_rf['level']} - {triage_rf['name']} ({triage_rf['triage_flag']})")
    print(f"Anomali WHO Plausibility           : {is_anom} | Violations: {viol}")


if __name__ == '__main__':
    main()
