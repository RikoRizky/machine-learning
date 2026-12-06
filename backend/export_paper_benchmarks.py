import os
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    median_absolute_error, confusion_matrix, recall_score, accuracy_score
)

os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from who_lms import calculate_all_who_zscores

# ========== KONSTANTA LABEL PMK NO. 2 TAHUN 2020 ==========
WAZ_CLASSES = [
    'Berat Badan Sangat Kurang',
    'Berat Badan Kurang',
    'Berat Badan Normal',
    'Risiko Berat Badan Lebih'
]
HAZ_CLASSES = [
    'Sangat Pendek',
    'Pendek',
    'Normal',
    'Tinggi'
]
WHZ_CLASSES = [
    'Gizi Buruk',
    'Gizi Kurang',
    'Gizi Baik (Normal)',
    'Berisiko Gizi Lebih',
    'Gizi Lebih',
    'Obesitas'
]

WHZ_SHORT_LABELS = [
    'Gizi Buruk\n(<-3 SD)',
    'Gizi Kurang\n([-3,-2))',
    'Gizi Baik\n([-2,+1])',
    'Risiko Lebih\n((+1,+2])',
    'Gizi Lebih\n((+2,+3])',
    'Obesitas\n(>+3 SD)'
]


def classify_waz_raw(z):
    if z < -3.0:
        return 'Berat Badan Sangat Kurang'
    elif z < -2.0:
        return 'Berat Badan Kurang'
    elif z <= 1.0:
        return 'Berat Badan Normal'
    return 'Risiko Berat Badan Lebih'


def classify_haz_raw(z):
    if z < -3.0:
        return 'Sangat Pendek'
    elif z < -2.0:
        return 'Pendek'
    elif z <= 3.0:
        return 'Normal'
    return 'Tinggi'


def classify_whz_raw(z):
    if z < -3.0:
        return 'Gizi Buruk'
    elif z < -2.0:
        return 'Gizi Kurang'
    elif z <= 1.0:
        return 'Gizi Baik (Normal)'
    elif z <= 2.0:
        return 'Berisiko Gizi Lebih'
    elif z <= 3.0:
        return 'Gizi Lebih'
    return 'Obesitas'


def load_prepared_data():
    raw_path = os.path.join(BASE_DIR, 'df_ml_multi_raw.pkl')
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"File {raw_path} tidak ditemukan.")

    df = joblib.load(raw_path).copy()
    df['Posyandu'] = df['Posyandu'].fillna('Tidak Diketahui').replace('', 'Tidak Diketahui')

    tgl_p = pd.to_datetime(df['Tgl Pendataan'])
    tgl_l = pd.to_datetime(df['Tgl Lahir'])
    df['Umur_Eksak'] = (tgl_p - tgl_l).dt.days / 30.4375
    df['Umur_Round'] = np.clip(np.round(df['Umur_Eksak']), 0, 60).astype(int)
    df['Umur (bln)'] = df['Umur_Eksak']

    for col in ['Berat (kg)', 'Tinggi (cm)', 'Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['JK_str'] = df['JK'].astype(str)
    df['JK'] = df['JK_str'].map({'M': 1, 'L': 1, 'F': 0, 'P': 0})
    df['child_proxy'] = (
        df['Tgl Lahir'].astype(str) + '_' +
        df['JK_str'] + '_' +
        df['Posyandu'].astype(str)
    )
    df['year'] = tgl_p.dt.year

    waz = df['Z-score BB/U']
    haz = df['Z-score TB/U']
    whz = df['Z-score BB/TB']
    bb = df['Berat (kg)']
    tb = df['Tinggi (cm)']
    age = df['Umur_Eksak']

    clean_mask = (
        (waz >= -6.0) & (waz <= 5.0) &
        (haz >= -6.0) & (haz <= 6.0) &
        (whz >= -5.0) & (whz <= 5.0) &
        (bb >= 1.5) & (bb <= 35.0) &
        (tb >= 38.0) & (tb <= 130.0) &
        ~((age <= 6.0) & (bb > 15.0))
    )
    return df, clean_mask


def fit_cal_table(train_df):
    """
    Kalibrasi tabel rata-rata dan SD bulanan berbasis regresi OLS per usia (0..60 bulan)
    dan jenis kelamin hanya dari data latih.
    """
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


def compute_regression_metrics(y_true, y_pred):
    r2s = r2_score(y_true, y_pred, multioutput='raw_values')
    return {
        'mean_r2': float(np.mean(r2s)),
        'r2_waz': float(r2s[0]),
        'r2_haz': float(r2s[1]),
        'r2_whz': float(r2s[2]),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'medae': float(median_absolute_error(y_true, y_pred))
    }


def print_regression_table(title, results_dict):
    print("\n" + "=" * 102)
    print(title)
    print("=" * 102)
    header = (
        f"{'Model':<38} | {'Mean R²':>7} | {'WAZ R²':>7} | {'HAZ R²':>7} | "
        f"{'WHZ R²':>7} | {'RMSE':>7} | {'MAE':>7} | {'MedAE':>7}"
    )
    print(header)
    print("-" * 102)
    for name, m in results_dict.items():
        print(
            f"{name:<38} | {m['mean_r2']:>7.4f} | {m['r2_waz']:>7.4f} | {m['r2_haz']:>7.4f} | "
            f"{m['r2_whz']:>7.4f} | {m['rmse']:>7.4f} | {m['mae']:>7.4f} | {m['medae']:>7.4f}"
        )


def compute_pmk_sensitivities(y_true, y_pred):
    # WAZ (4 kelas)
    wt = [classify_waz_raw(v) for v in y_true[:, 0]]
    wp = [classify_waz_raw(v) for v in y_pred[:, 0]]
    w_recalls = recall_score(wt, wp, labels=WAZ_CLASSES, average=None, zero_division=0)
    w_acc = accuracy_score(wt, wp)

    # HAZ (4 kelas) + biner stunting (< -2.0 SD)
    ht = [classify_haz_raw(v) for v in y_true[:, 1]]
    hp = [classify_haz_raw(v) for v in y_pred[:, 1]]
    h_recalls = recall_score(ht, hp, labels=HAZ_CLASSES, average=None, zero_division=0)
    h_acc = accuracy_score(ht, hp)
    stunt_t = (y_true[:, 1] < -2.0)
    stunt_p = (y_pred[:, 1] < -2.0)
    stunt_sens = float(np.sum(stunt_t & stunt_p) / np.sum(stunt_t))

    # WHZ (6 kelas)
    wht = [classify_whz_raw(v) for v in y_true[:, 2]]
    whp = [classify_whz_raw(v) for v in y_pred[:, 2]]
    wh_recalls = recall_score(wht, whp, labels=WHZ_CLASSES, average=None, zero_division=0)
    wh_acc = accuracy_score(wht, whp)

    return {
        'waz_acc': float(w_acc),
        'waz_recalls': dict(zip(WAZ_CLASSES, [float(r) for r in w_recalls])),
        'haz_acc': float(h_acc),
        'haz_recalls': dict(zip(HAZ_CLASSES, [float(r) for r in h_recalls])),
        'haz_stunting_sens': stunt_sens,
        'whz_acc': float(wh_acc),
        'whz_recalls': dict(zip(WHZ_CLASSES, [float(r) for r in wh_recalls])),
        'whz_cm': confusion_matrix(wht, whp, labels=WHZ_CLASSES)
    }


def plot_whz_confusion_matrices(cm_rf, cm_who, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.8), dpi=400)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.10, right=0.89, top=0.82, bottom=0.18, wspace=0.42)

    panels = [
        (axes[0], cm_rf, 'A. Multi-Output RF (1×100) — OOF (n = 40.026)', True),
        (axes[1], cm_who, 'B. WHO 2006 LMS (Mesin Utama / SafeGuard) — OOF (n = 40.026)', False)
    ]

    for ax, cm, title, show_ylabel in panels:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

        im = ax.imshow(cm_pct, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=100.0)
        ax.set_title(title, fontsize=11.5, fontweight='bold', color='#0f2d59', pad=12)

        ticks = np.arange(len(WHZ_CLASSES))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(WHZ_SHORT_LABELS, fontsize=8.5, fontweight='bold', rotation=25, ha='right')
        ax.set_yticklabels(WHZ_SHORT_LABELS, fontsize=8.5, fontweight='bold')
        ax.set_xlabel('Prediksi Kelas PMK No. 2/2020 (WHZ)', fontsize=9.8, fontweight='bold', color='#1a202c', labelpad=8)
        if show_ylabel:
            ax.set_ylabel('Label Aktual Repositori (WHZ)', fontsize=9.8, fontweight='bold', color='#1a202c', labelpad=8)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cnt = cm[i, j]
                pct = cm_pct[i, j]
                text_color = 'white' if pct >= 55.0 else '#0f172a'
                cell_text = f"{cnt:,}\n({pct:.2f}%)" if (i == 0 and j == 0) else f"{cnt:,}\n({pct:.1f}%)"
                weight = 'bold' if (i == j or (i == 0 and j <= 1)) else 'normal'
                ax.text(j, i, cell_text, ha='center', va='center', color=text_color, fontsize=7.8, fontweight=weight)

        # Sorot sel kritis Gizi Buruk (baris 0, kolom 0)
        rect = plt.Rectangle((-0.48, -0.48), 0.96, 0.96, fill=False, edgecolor='#dc2626', linewidth=2.2)
        ax.add_patch(rect)

    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Sensitivitas / Persentase per Kelas Aktual (%)', fontsize=9.8, fontweight='bold', color='#1a202c', labelpad=10)

    rf_gb_sens = cm_rf[0, 0] / cm_rf[0].sum() * 100.0
    who_gb_sens = cm_who[0, 0] / cm_who[0].sum() * 100.0
    rf_gb_str = f"{rf_gb_sens:.2f}".replace('.', ',')
    who_gb_str = f"{who_gb_sens:.2f}".replace('.', ',')
    fig.suptitle(
        f'Matriks Konfusi 6-Kelas Status Gizi BB/TB (WHZ) Out-of-Fold PMK No. 2/2020\n'
        f'Sensitivitas Gizi Buruk Akut (n = {cm_rf[0].sum()}): Multi-Output RF = {rf_gb_str}% vs. WHO 2006 LMS = {who_gb_str}%',
        fontsize=12.8, fontweight='bold', color='#0f2d59', y=0.95
    )

    plt.savefig(out_path, dpi=400, bbox_inches='tight')
    plt.close(fig)


def main():
    print("=" * 102)
    print(f"BENCHMARK KOMPARATIF NASKAH TEKNOSI (scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__})")
    print("=" * 102)

    df_raw, clean_mask = load_prepared_data()
    df_clean = df_raw[clean_mask].copy()
    print(f"Total baris mentah : {len(df_raw):,}")
    print(f"Total baris bersih : {len(df_clean):,} (tersaring {(~clean_mask).sum():,} baris)")
    print(f"Proksi unik (raw)  : {df_raw['child_proxy'].nunique():,}")

    fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
    target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

    # =========================================================================
    # 1. 5-FOLD GROUPKFOLD (groups=child_proxy, filter hanya di fold latih)
    # =========================================================================
    gkf = GroupKFold(n_splits=5)
    groups = df_raw['child_proxy'].values

    oof_dt = np.zeros((len(df_raw), 3))
    oof_sr = np.zeros((len(df_raw), 3))
    oof_mr = np.zeros((len(df_raw), 3))
    oof_hyb = np.zeros((len(df_raw), 3))
    oof_who = np.zeros((len(df_raw), 3))

    for fold, (trn_idx, val_idx) in enumerate(gkf.split(df_raw, groups=groups)):
        trn_c = [i for i in trn_idx if clean_mask.iloc[i]]
        val_c = [i for i in val_idx if clean_mask.iloc[i]]

        tr_df = df_raw.iloc[trn_c]
        va_df = df_raw.iloc[val_c]
        X_tr, y_tr = tr_df[fitur_kolom], tr_df[target_kolom]
        X_va = va_df[fitur_kolom]

        # 1) DecisionTreeRegressor
        dt = DecisionTreeRegressor(max_depth=20, min_samples_leaf=2, random_state=42)
        dt.fit(X_tr, y_tr)
        oof_dt[val_c] = dt.predict(X_va)

        # 2) Single-Output RF (3x100)
        for k in range(3):
            rf_s = RandomForestRegressor(
                n_estimators=100, max_depth=20, min_samples_leaf=2,
                bootstrap=True, random_state=42, n_jobs=-1
            )
            rf_s.fit(X_tr, y_tr.iloc[:, k])
            oof_sr[val_c, k] = rf_s.predict(X_va)

        # 3) Multi-Output RF (1x100)
        rf_m = RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=2,
            bootstrap=True, random_state=42, n_jobs=-1
        )
        rf_m.fit(X_tr, y_tr)
        p_mr = rf_m.predict(X_va)
        oof_mr[val_c] = p_mr

        # 4) Hibrida (CalTable WAZ/HAZ + Multi-Output RF WHZ)
        cal_tbl = fit_cal_table(tr_df)
        oof_hyb[val_c] = predict_cal_table_hybrid(cal_tbl, va_df, p_mr)

        # 5) WHO 2006 LMS (OOF referensial)
        jks_va = va_df['JK_str'].values
        ages_va = va_df['Umur (bln)'].values
        bbs_va = va_df['Berat (kg)'].values
        tbs_va = va_df['Tinggi (cm)'].values
        for local_i, orig_i in enumerate(val_c):
            w_res = calculate_all_who_zscores(jks_va[local_i], ages_va[local_i], bbs_va[local_i], tbs_va[local_i])
            oof_who[orig_i, 0] = w_res['waz']
            oof_who[orig_i, 1] = w_res['haz']
            oof_who[orig_i, 2] = w_res['whz']

        print(f"  [5-Fold] Fold {fold + 1}/5 selesai (n_train={len(trn_c):,}, n_test_clean={len(val_c):,})")

    clean_idx_all = np.where(clean_mask)[0]
    y_true_oof = df_raw.iloc[clean_idx_all][target_kolom].values
    oof_models = {
        'DecisionTreeRegressor (d=20, l=2)': oof_dt[clean_idx_all],
        'Single-Output RF (3x100)': oof_sr[clean_idx_all],
        'Multi-Output RF (1x100)': oof_mr[clean_idx_all],
        'Hibrida (CalTable + Multi-RF WHZ)': oof_hyb[clean_idx_all],
        'WHO 2006 LMS (Mesin Utama)': oof_who[clean_idx_all]
    }
    res_5fold = {name: compute_regression_metrics(y_true_oof, pred) for name, pred in oof_models.items()}
    print_regression_table("HASIL 5-FOLD GROUPKFOLD OOF PADA DATA BERSIH (n = 40.026)", res_5fold)

    # =========================================================================
    # 2. TEMPORAL SPLIT (2021-2023 n = 8.317 vs 2024 n = 31.709)
    # =========================================================================
    train_temp = df_clean[df_clean['year'] <= 2023]
    test_temp = df_clean[df_clean['year'] == 2024]
    assert len(train_temp) == 8317, f"Ekspektasi n_train=8317, didapat {len(train_temp)}"
    assert len(test_temp) == 31709, f"Ekspektasi n_test=31709, didapat {len(test_temp)}"

    X_tr_t, y_tr_t = train_temp[fitur_kolom], train_temp[target_kolom]
    X_te_t, y_te_t = test_temp[fitur_kolom], test_temp[target_kolom].values

    dt_t = DecisionTreeRegressor(max_depth=20, min_samples_leaf=2, random_state=42).fit(X_tr_t, y_tr_t)
    p_dt_t = dt_t.predict(X_te_t)

    p_sr_t = np.zeros_like(p_dt_t)
    for k in range(3):
        rf_st = RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=2,
            bootstrap=True, random_state=42, n_jobs=-1
        ).fit(X_tr_t, y_tr_t.iloc[:, k])
        p_sr_t[:, k] = rf_st.predict(X_te_t)

    rf_mt = RandomForestRegressor(
        n_estimators=100, max_depth=20, min_samples_leaf=2,
        bootstrap=True, random_state=42, n_jobs=-1
    ).fit(X_tr_t, y_tr_t)
    p_mr_t = rf_mt.predict(X_te_t)

    cal_t = fit_cal_table(train_temp)
    p_hyb_t = predict_cal_table_hybrid(cal_t, test_temp, p_mr_t)

    # WHO LMS pada test_temp (sudah dihitung di oof_who)
    temp_test_positions = df_clean['year'].values == 2024
    p_who_t = oof_who[clean_idx_all][temp_test_positions]

    temp_models = {
        'DecisionTreeRegressor (d=20, l=2)': p_dt_t,
        'Single-Output RF (3x100)': p_sr_t,
        'Multi-Output RF (1x100)': p_mr_t,
        'Hibrida (CalTable + Multi-RF WHZ)': p_hyb_t,
        'WHO 2006 LMS (Mesin Utama)': p_who_t
    }
    res_temp = {name: compute_regression_metrics(y_te_t, pred) for name, pred in temp_models.items()}
    print_regression_table("HASIL TEMPORAL SPLIT: LATIH 2021-2023 (n = 8.317) -> UJI 2024 (n = 31.709)", res_temp)

    # =========================================================================
    # 3. SENSITIVITAS OOF PMK NO. 2/2020 (WAZ / HAZ / WHZ)
    # =========================================================================
    print("\n" + "=" * 102)
    print("SENSITIVITAS (RECALL) OUT-OF-FOLD PMK NO. 2/2020 (n = 40.026)")
    print("=" * 102)
    pmk_results = {}
    for name, pred in oof_models.items():
        pmk = compute_pmk_sensitivities(y_true_oof, pred)
        pmk_results[name] = pmk
        print(f"\n▶ {name}")
        print(f"  [WAZ - 4 Kelas] Akurasi: {pmk['waz_acc']*100:.2f}% | "
              + " | ".join(f"{k}: {v*100:.2f}%" for k, v in pmk['waz_recalls'].items()))
        print(f"  [HAZ - 4 Kelas] Akurasi: {pmk['haz_acc']*100:.2f}% | Stunting (HAZ<-2): {pmk['haz_stunting_sens']*100:.2f}% | "
              + " | ".join(f"{k}: {v*100:.2f}%" for k, v in pmk['haz_recalls'].items()))
        print(f"  [WHZ - 6 Kelas] Akurasi: {pmk['whz_acc']*100:.2f}% | "
              + " | ".join(f"{k}: {v*100:.2f}%" for k, v in pmk['whz_recalls'].items()))

    # =========================================================================
    # 4. SIMPAN GAMBAR MATRIKS KONFUSI 6-KELAS WHZ (400 DPI, BAHASA INDONESIA)
    # =========================================================================
    cm_rf_whz = pmk_results['Multi-Output RF (1x100)']['whz_cm']
    cm_who_whz = pmk_results['WHO 2006 LMS (Mesin Utama)']['whz_cm']

    fig_path = os.path.join(ROOT_DIR, 'fig4_sklearn_400dpi.png')
    plot_whz_confusion_matrices(cm_rf_whz, cm_who_whz, fig_path)
    print(f"\n✅ Gambar matriks konfusi 6-kelas WHZ (400 DPI) berhasil disimpan ke: {fig_path}")


if __name__ == '__main__':
    main()
