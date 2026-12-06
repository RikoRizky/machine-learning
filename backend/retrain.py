import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, 
    median_absolute_error, confusion_matrix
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

print("=" * 80)
print("1. AUDIT DATA & PENYARINGAN ANOMALI (DATA HYGIENE)")
print("=" * 80)

def load_or_fetch_raw_data():
    raw_df_path = os.path.join(BASE_DIR, 'df_ml_multi_raw.pkl')
    if os.path.exists(raw_df_path):
        try:
            df = joblib.load(raw_df_path)
            if len(df) == 40071:
                print(f"✅ Data mentah valid dimuat dari {raw_df_path}: {len(df):,} baris.")
                return df
            else:
                print(f"⚠️ {raw_df_path} berisi {len(df):,} baris (harus 40.071). Menarik ulang dari MySQL...")
        except Exception as e:
            print(f"⚠️ Gagal membaca {raw_df_path}: {e}. Menarik ulang dari MySQL...")

    import mysql.connector
    params = [
        {'host': 'localhost', 'user': 'root', 'password': '', 'database': 'kaggle'},
        {'host': '127.0.0.1', 'user': 'root', 'password': '', 'database': 'kaggle', 'port': 3306},
        {'unix_socket': '/Applications/XAMPP/xamppfiles/var/mysql/mysql.sock', 'user': 'root', 'password': '', 'database': 'kaggle'}
    ]
    conn = None
    for p in params:
        try:
            conn = mysql.connector.connect(**p)
            print("✅ Terhubung ke database MySQL kaggle.")
            break
        except Exception:
            continue

    if conn is None:
        raise RuntimeError("Gagal terhubung ke MySQL database kaggle dan df_ml_multi_raw.pkl tidak tersedia!")

    cursor = conn.cursor()
    print("Mengambil data dari 5 tabel (Pendataan, Anak, Wilayah, Puskesmas, Posyandu)...")
    cursor.execute("SELECT * FROM Pendataan")
    df_pendataan = pd.DataFrame(cursor.fetchall(), columns=[i[0] for i in cursor.description])

    cursor.execute("SELECT * FROM Anak")
    df_anak = pd.DataFrame(cursor.fetchall(), columns=[i[0] for i in cursor.description])

    cursor.execute("SELECT * FROM Wilayah")
    df_wilayah = pd.DataFrame(cursor.fetchall(), columns=[i[0] for i in cursor.description])

    cursor.execute("SELECT * FROM Puskesmas")
    df_puskesmas = pd.DataFrame(cursor.fetchall(), columns=[i[0] for i in cursor.description])

    cursor.execute("SELECT * FROM Posyandu")
    df_posyandu = pd.DataFrame(cursor.fetchall(), columns=[i[0] for i in cursor.description])
    cursor.close()
    conn.close()

    df = df_pendataan
    df = df.merge(df_anak, left_on='Anak_id_anak', right_on='id_anak', how='left')
    df = df.merge(df_wilayah, left_on='Wilayah_id_wilayah', right_on='id_wilayah', how='left')
    df = df.merge(df_puskesmas, left_on='Puskesmas_id_puskesmas', right_on='id_puskesmas', how='left')
    df = df.merge(df_posyandu, left_on='Posyandu_id_posyandu', right_on='id_posyandu', how='left')

    kolom_yang_diinginkan = [
        'id_pendataan', 'jk', 'tgl_lahir', 'nama_kota', 'nama_kecamatan',
        'nama_puskesmas', 'nama_posyandu',
        'tgl_pendataan', 'usia', 'bb', 'tb', 'bb_u', 'z_score_w/a',
        'tb_u', 'z_score_h/a', 'bb_tb', 'z_score_w/h'
    ]
    kolom_ada = [col for col in kolom_yang_diinginkan if col in df.columns]
    df = df[kolom_ada]

    df = df.rename(columns={
        'id_pendataan': 'No',
        'jk': 'JK',
        'tgl_lahir': 'Tgl Lahir',
        'nama_kota': 'Kab/Kota',
        'nama_kecamatan': 'Kecamatan',
        'nama_puskesmas': 'Puskesmas',
        'nama_posyandu': 'Posyandu',
        'tgl_pendataan': 'Tgl Pendataan',
        'usia': 'Umur (bln)',
        'bb': 'Berat (kg)',
        'tb': 'Tinggi (cm)',
        'bb_u': 'Status BB/U',
        'z_score_w/a': 'Z-score BB/U',
        'tb_u': 'Status TB/U',
        'z_score_h/a': 'Z-score TB/U',
        'bb_tb': 'Status BB/TB',
        'z_score_w/h': 'Z-score BB/TB'
    })

    urutan = ['No', 'JK', 'Tgl Lahir', 'Kab/Kota', 'Kecamatan', 'Puskesmas', 'Posyandu',
              'Tgl Pendataan', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)',
              'Status BB/U', 'Z-score BB/U', 'Status TB/U', 'Z-score TB/U',
              'Status BB/TB', 'Z-score BB/TB']
    urutan_final = [kol for kol in urutan if kol in df.columns]
    df = df[urutan_final]

    if len(df) >= 40000:
        joblib.dump(df, raw_df_path)
        print(f"✅ Data mentah {len(df):,} baris berhasil disimpan permanen ke {raw_df_path}")
    return df

df_raw = load_or_fetch_raw_data()
print(f"Total baris mentah di dataset: {len(df_raw):,} baris")

# 1. Pertahankan Posyandu kosong (354 baris) sebagai 'Tidak Diketahui'
posyandu_empty_count = (df_raw['Posyandu'].isna() | (df_raw['Posyandu'] == '')).sum()
df_raw['Posyandu'] = df_raw['Posyandu'].fillna('Tidak Diketahui').replace('', 'Tidak Diketahui')
print(f"Nama Posyandu kosong: {posyandu_empty_count} baris dipertahankan sebagai 'Tidak Diketahui'")

# 2. Hitung umur eksak dalam bulan berbasis hari: (tgl_pendataan - tgl_lahir).days / 30.4375
tgl_p = pd.to_datetime(df_raw['Tgl Pendataan'])
tgl_l = pd.to_datetime(df_raw['Tgl Lahir'])
df_raw['Umur_Eksak'] = (tgl_p - tgl_l).dt.days / 30.4375
df_raw['Umur (bln)'] = df_raw['Umur_Eksak']  # gunakan umur eksak

# Konversi numerik
for col in ['Berat (kg)', 'Tinggi (cm)', 'Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']:
    df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')

# Encoding jenis kelamin: F=0, M=1
le_jk = LabelEncoder()
le_jk.fit(['F', 'M'])
df_raw['JK_enc'] = df_raw['JK'].map({'M': 1, 'L': 1, 'F': 0, 'P': 0})
df_raw['JK_num'] = df_raw['JK_enc']

fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']

# 3. Filter Biologis WHO 2006 Plausibility Flags + Batas Fisik Balita
waz = df_raw['Z-score BB/U']
haz = df_raw['Z-score TB/U']
whz = df_raw['Z-score BB/TB']
bb = df_raw['Berat (kg)']
tb = df_raw['Tinggi (cm)']
age = df_raw['Umur_Eksak']

clean_mask = (
    (waz >= -6.0) & (waz <= 5.0) &
    (haz >= -6.0) & (haz <= 6.0) &
    (whz >= -5.0) & (whz <= 5.0) &
    (bb >= 1.5) & (bb <= 35.0) &
    (tb >= 38.0) & (tb <= 130.0) &
    ~((age <= 6.0) & (bb > 15.0))
)

# Bandingkan dengan filter lama (|Z| <= 5.0)
old_mask = (
    (waz.abs() <= 5.0) &
    (haz.abs() <= 5.0) &
    (whz.abs() <= 5.0) &
    (bb >= 1.5) & (bb <= 35.0) &
    (tb >= 38.0) & (tb <= 130.0) &
    ~((age <= 6.0) & (bb > 15.0))
)

n_clean = int(clean_mask.sum())
n_filtered = int((~clean_mask).sum())
n_old_clean = int(old_mask.sum())
n_old_filtered = int((~old_mask).sum())
n_rescued = n_clean - n_old_clean

print(f"Filter Lama (|Z| <= 5.0 SD)       : Bersih = {n_old_clean:,} | Tersaring = {n_old_filtered:,}")
print(f"WHO 2006 Plausibility Flags Baru  : Bersih = {n_clean:,} | Tersaring = {n_filtered:,}")
print(f"✅ Kasus ekstrem valid diselamatkan : {n_rescued} baris (Target: 218 baris diselamatkan, 45 baris rusak disaring, 40.026 rekaman bersih)")
assert n_clean == 40026, f"Ekspektasi 40.026 rekaman bersih, didapat {n_clean}"
assert n_filtered == 45, f"Ekspektasi 45 baris tersaring, didapat {n_filtered}"

# 4. Proksi Identitas Anak Longitudinal
df_raw['child_proxy'] = (
    df_raw['Tgl Lahir'].astype(str) + '_' + 
    df_raw['JK'].astype(str) + '_' + 
    df_raw['Posyandu'].astype(str)
)
n_proxies = df_raw['child_proxy'].nunique()
print(f"Proksi identitas anak (Tgl Lahir, JK, Posyandu): {n_proxies:,} proksi unik.")

# Ganti kolom JK menjadi numerik 0/1 untuk fitur model
df_raw['JK_str'] = df_raw['JK']
df_raw['JK'] = df_raw['JK_enc']

print("\n" + "=" * 80)
print("2. 5-FOLD GROUPKFOLD & UJI T TEPAT (NADEAU-BENGIO)")
print("=" * 80)

fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

gkf = GroupKFold(n_splits=5)
groups = df_raw['child_proxy'].values

# Tempat penampungan prediksi Out-of-Fold
oof_clean_pred = np.zeros((len(df_raw), 3))
oof_raw_pred = np.zeros((len(df_raw), 3))
oof_lr_pred = np.zeros((len(df_raw), 3))
oof_dt_pred = np.zeros((len(df_raw), 3))
oof_who_pred = np.zeros((len(df_raw), 3))

fold_clean_metrics = []
fold_raw_metrics = []
fold_lr_metrics = []

for fold, (trn_idx, val_idx) in enumerate(gkf.split(df_raw, groups=groups)):
    # PENTING: Penyaringan outlier HANYA dilakukan pada training fold!
    trn_clean_idx = [i for i in trn_idx if clean_mask.iloc[i]]
    val_clean_idx = [i for i in val_idx if clean_mask.iloc[i]]
    
    X_tr = df_raw.iloc[trn_clean_idx][fitur_kolom]
    y_tr = df_raw.iloc[trn_clean_idx][target_kolom]
    
    # Model Utama: Multi-Output Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    
    # Baseline Model: Regresi Linier & Decision Tree Regressor
    lr = LinearRegression()
    lr.fit(X_tr, y_tr)

    dt = DecisionTreeRegressor(max_depth=20, min_samples_leaf=2, random_state=42)
    dt.fit(X_tr, y_tr)
    
    # Evaluasi pada Test Fold Bersih
    X_val_clean = df_raw.iloc[val_clean_idx][fitur_kolom]
    y_val_clean = df_raw.iloc[val_clean_idx][target_kolom].values
    
    pred_val_clean = rf.predict(X_val_clean)
    pred_lr_clean = lr.predict(X_val_clean)
    pred_dt_clean = dt.predict(X_val_clean)
    oof_clean_pred[val_clean_idx] = pred_val_clean
    oof_lr_pred[val_clean_idx] = pred_lr_clean
    oof_dt_pred[val_clean_idx] = pred_dt_clean

    # Prediksi Out-of-Fold Mesin Utama WHO 2006 LMS
    jk_vals = df_raw.iloc[val_clean_idx]['JK_str'].values
    age_vals = df_raw.iloc[val_clean_idx]['Umur (bln)'].values
    bb_vals = df_raw.iloc[val_clean_idx]['Berat (kg)'].values
    tb_vals = df_raw.iloc[val_clean_idx]['Tinggi (cm)'].values
    for local_pos, orig_idx in enumerate(val_clean_idx):
        who_res = calculate_all_who_zscores(
            jk_vals[local_pos], age_vals[local_pos], bb_vals[local_pos], tb_vals[local_pos]
        )
        oof_who_pred[orig_idx, 0] = who_res['waz']
        oof_who_pred[orig_idx, 1] = who_res['haz']
        oof_who_pred[orig_idx, 2] = who_res['whz']
    
    r2_cln = r2_score(y_val_clean, pred_val_clean, multioutput='raw_values')
    rmse_cln = np.sqrt(mean_squared_error(y_val_clean, pred_val_clean))
    mae_cln = mean_absolute_error(y_val_clean, pred_val_clean)
    medae_cln = median_absolute_error(y_val_clean, pred_val_clean)
    fold_clean_metrics.append({
        'fold': fold + 1,
        'r2': r2_cln,
        'mean_r2': float(np.mean(r2_cln)),
        'rmse': float(rmse_cln),
        'mae': float(mae_cln),
        'medae': float(medae_cln),
        'n_train': len(trn_clean_idx),
        'n_test': len(val_clean_idx)
    })
    
    # Baseline LR metric
    rmse_lr = np.sqrt(mean_squared_error(y_val_clean, pred_lr_clean))
    fold_lr_metrics.append(rmse_lr)
    
    # Evaluasi pada Test Fold Mentah (Outlier tidak disaring)
    X_val_raw = df_raw.iloc[val_idx][fitur_kolom]
    y_val_raw = df_raw.iloc[val_idx][target_kolom].values
    pred_val_raw = rf.predict(X_val_raw)
    oof_raw_pred[val_idx] = pred_val_raw
    
    r2_rw = r2_score(y_val_raw, pred_val_raw, multioutput='raw_values')
    rmse_rw = np.sqrt(mean_squared_error(y_val_raw, pred_val_raw))
    mae_rw = mean_absolute_error(y_val_raw, pred_val_raw)
    medae_rw = median_absolute_error(y_val_raw, pred_val_raw)
    fold_raw_metrics.append({
        'fold': fold + 1,
        'r2': r2_rw,
        'mean_r2': float(np.mean(r2_rw)),
        'rmse': float(rmse_rw),
        'mae': float(mae_rw),
        'medae': float(medae_rw),
        'n_test': len(val_idx)
    })
    
    print(f"Fold {fold+1}: Test Bersih R² = {np.mean(r2_cln):.4f} (RMSE: {rmse_cln:.4f}, MAE: {mae_cln:.4f}) | Test Mentah R² = {np.mean(r2_rw):.4f}")

clean_idx_all = np.where(clean_mask)[0]
y_true_clean_all = df_raw.iloc[clean_idx_all][target_kolom].values
y_pred_clean_all = oof_clean_pred[clean_idx_all]
y_lr_clean_all = oof_lr_pred[clean_idx_all]
y_dt_clean_all = oof_dt_pred[clean_idx_all]
y_hybrid_clean_all = oof_who_pred[clean_idx_all]

overall_r2_clean = r2_score(y_true_clean_all, y_pred_clean_all, multioutput='raw_values')
overall_rmse_clean = float(np.sqrt(mean_squared_error(y_true_clean_all, y_pred_clean_all)))
overall_mae_clean = float(mean_absolute_error(y_true_clean_all, y_pred_clean_all))
overall_medae_clean = float(median_absolute_error(y_true_clean_all, y_pred_clean_all))

overall_r2_lr = r2_score(y_true_clean_all, y_lr_clean_all, multioutput='raw_values')
overall_rmse_lr = float(np.sqrt(mean_squared_error(y_true_clean_all, y_lr_clean_all)))
overall_mae_lr = float(mean_absolute_error(y_true_clean_all, y_lr_clean_all))

overall_r2_dt = r2_score(y_true_clean_all, y_dt_clean_all, multioutput='raw_values')
overall_rmse_dt = float(np.sqrt(mean_squared_error(y_true_clean_all, y_dt_clean_all)))
overall_mae_dt = float(mean_absolute_error(y_true_clean_all, y_dt_clean_all))

overall_r2_hybrid = r2_score(y_true_clean_all, y_hybrid_clean_all, multioutput='raw_values')

y_true_raw_all = df_raw[target_kolom].values
y_pred_raw_all = oof_raw_pred

overall_r2_raw = r2_score(y_true_raw_all, y_pred_raw_all, multioutput='raw_values')
overall_rmse_raw = float(np.sqrt(mean_squared_error(y_true_raw_all, y_pred_raw_all)))
overall_mae_raw = float(mean_absolute_error(y_true_raw_all, y_pred_raw_all))
overall_medae_raw = float(median_absolute_error(y_true_raw_all, y_pred_raw_all))

print(f"\n--- Ringkasan 5-Fold GroupKFold ---")
print(f"Test Set Bersih (n = {len(clean_idx_all):,}):")
print(f"  R² WAZ: {overall_r2_clean[0]:.4f} | R² HAZ: {overall_r2_clean[1]:.4f} | R² WHZ: {overall_r2_clean[2]:.4f}")
print(f"  Mean R²: {overall_r2_clean.mean():.4f} | RMSE: {overall_rmse_clean:.4f} | MAE: {overall_mae_clean:.4f} | MedAE: {overall_medae_clean:.4f}")
print(f"Test Set Mentah (n = {len(df_raw):,}):")
print(f"  Mean R²: {overall_r2_raw.mean():.4f} | RMSE: {overall_rmse_raw:.4f} | MAE: {overall_mae_raw:.4f} | MedAE: {overall_medae_raw:.4f}")

# ---------------- UJI-T BERPASANGAN TERKOREKSI NADEAU-BENGIO ----------------
K = 5
rf_fold_rmses = np.array([f['rmse'] for f in fold_clean_metrics])
lr_fold_rmses = np.array(fold_lr_metrics)
diffs = lr_fold_rmses - rf_fold_rmses
mean_diff = float(np.mean(diffs))
sample_var = float(np.var(diffs, ddof=1))

mean_n_train = np.mean([f['n_train'] for f in fold_clean_metrics])
mean_n_test = np.mean([f['n_test'] for f in fold_clean_metrics])
C_factor = (1.0 / K) + (mean_n_test / mean_n_train)
corrected_var = C_factor * sample_var
t_stat = mean_diff / np.sqrt(corrected_var) if corrected_var > 0 else 0.0
df_t = K - 1
p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df=df_t))

print(f"\n--- Uji-t Terkoreksi Nadeau–Bengio (RF vs Linear Regression) ---")
print(f"  Rata-rata delta RMSE : {mean_diff:.4f}")
print(f"  Faktor koreksi C     : {C_factor:.4f}")
print(f"  t-statistic          : {t_stat:.4f} (df = {df_t})")
print(f"  p-value              : {p_val:.4e} {'(Signifikan p < 0.001)' if p_val < 0.001 else ''}")

# ---------------- EVALUASI KLINIS OUT-OF-FOLD (PMK NO. 2/2020) ----------------
print("\n--- Evaluasi Klinis Out-of-Fold PMK No. 2/2020 (Severe Wasting & Stunting) ---")
sw_true = (y_true_clean_all[:, 2] < -3.0)
sw_pred_rf = (y_pred_clean_all[:, 2] < -3.0)
sw_pred_hybrid = (y_hybrid_clean_all[:, 2] < -3.0)

tn, fp, fn, tp = confusion_matrix(sw_true, sw_pred_rf).ravel()
sens_rf = tp / (tp + fn) if (tp + fn) > 0 else 0.0
spec_rf = tn / (tn + fp) if (tn + fp) > 0 else 0.0
prec_rf = tp / (tp + fp) if (tp + fp) > 0 else 0.0
f1_rf = 2 * prec_rf * sens_rf / (prec_rf + sens_rf) if (prec_rf + sens_rf) > 0 else 0.0

tn_h, fp_h, fn_h, tp_h = confusion_matrix(sw_true, sw_pred_hybrid).ravel()
sens_hybrid = tp_h / (tp_h + fn_h) if (tp_h + fn_h) > 0 else 0.0
spec_hybrid = tn_h / (tn_h + fp_h) if (tn_h + fp_h) > 0 else 0.0

print(f"Severe Wasting WHZ < -3.0 SD (n = {sw_true.sum()}):")
print(f"  RF Multi-Output : Sensitivitas = {sens_rf*100:.2f}%, Spesifisitas = {spec_rf*100:.2f}%, Presisi = {prec_rf*100:.2f}%, F1 = {f1_rf:.4f}")
print(f"  Hybrid SafeGuard (WHO LMS OOF): Sensitivitas = {sens_hybrid*100:.2f}%, Spesifisitas = {spec_hybrid*100:.2f}%")

stunt_true = (y_true_clean_all[:, 1] < -2.0)
stunt_pred_rf = (y_pred_clean_all[:, 1] < -2.0)
tn_s, fp_s, fn_s, tp_s = confusion_matrix(stunt_true, stunt_pred_rf).ravel()
sens_stunt = tp_s / (tp_s + fn_s)
spec_stunt = tn_s / (tn_s + fp_s)
print(f"Stunting HAZ < -2.0 SD (n = {stunt_true.sum()}): Sensitivitas = {sens_stunt*100:.2f}%, Spesifisitas = {spec_stunt*100:.2f}%")

print("\n" + "=" * 80)
print("3. TEMPORAL SPLIT (2021-2023 vs 2024) & KONTROL ACAK")
print("=" * 80)

df_clean = df_raw[clean_mask].copy()
df_clean['year'] = pd.to_datetime(df_clean['Tgl Pendataan']).dt.year

train_temp = df_clean[df_clean['year'] <= 2023]
test_temp = df_clean[df_clean['year'] == 2024]
n_temp_tr = len(train_temp)
n_temp_te = len(test_temp)
print(f"Temporal Split: Latih (2021-2023) n = {n_temp_tr:,} | Uji (2024) n = {n_temp_te:,}")

rf_temp = RandomForestRegressor(
    n_estimators=100, max_depth=20, min_samples_leaf=2,
    bootstrap=True, random_state=42, n_jobs=-1
)
rf_temp.fit(train_temp[fitur_kolom], train_temp[target_kolom])
pred_temp = rf_temp.predict(test_temp[fitur_kolom])

r2_temp = r2_score(test_temp[target_kolom], pred_temp, multioutput='raw_values')
rmse_temp = float(np.sqrt(mean_squared_error(test_temp[target_kolom], pred_temp)))
mae_temp = float(mean_absolute_error(test_temp[target_kolom], pred_temp))
medae_temp = float(median_absolute_error(test_temp[target_kolom], pred_temp))
print(f"Temporal Split Uji (2024): Mean R² = {r2_temp.mean():.4f} (WAZ: {r2_temp[0]:.4f}, HAZ: {r2_temp[1]:.4f}, WHZ: {r2_temp[2]:.4f}) | RMSE: {rmse_temp:.4f} | MAE: {mae_temp:.4f}")

# Kontrol Acak berukuran setara
train_rand = df_clean.sample(n=n_temp_tr, random_state=42)
test_rand = df_clean.drop(train_rand.index)
rf_rand = RandomForestRegressor(
    n_estimators=100, max_depth=20, min_samples_leaf=2,
    bootstrap=True, random_state=42, n_jobs=-1
)
rf_rand.fit(train_rand[fitur_kolom], train_rand[target_kolom])
pred_rand = rf_rand.predict(test_rand[fitur_kolom])

r2_rand = r2_score(test_rand[target_kolom], pred_rand, multioutput='raw_values')
rmse_rand = float(np.sqrt(mean_squared_error(test_rand[target_kolom], pred_rand)))
mae_rand = float(mean_absolute_error(test_rand[target_kolom], pred_rand))
medae_rand = float(median_absolute_error(test_rand[target_kolom], pred_rand))
print(f"Kontrol Acak Uji (n = {len(test_rand):,}): Mean R² = {r2_rand.mean():.4f} (WAZ: {r2_rand[0]:.4f}, HAZ: {r2_rand[1]:.4f}, WHZ: {r2_rand[2]:.4f}) | RMSE: {rmse_rand:.4f} | MAE: {mae_rand:.4f}")

print("\n" + "=" * 80)
print("4. PELATIHAN MODEL UTAMA & FITUR IMPORTANCE")
print("=" * 80)

# Latih Model Final pada seluruh data bersih (n = 40.026)
X_final = df_clean[fitur_kolom]
y_final = df_clean[target_kolom]

rf_final = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
rf_final.fit(X_final, y_final)
print("✅ Model Final Multi-Output RF berhasil dilatih pada seluruh data bersih (n = 40.026)!")

# Model Pembanding Data Mentah (n = 40.071)
df_raw_clean_drop = df_raw.dropna(subset=fitur_kolom + target_kolom)
X_raw_all = df_raw_clean_drop[fitur_kolom]
y_raw_all = df_raw_clean_drop[target_kolom]
rf_raw_all = RandomForestRegressor(
    n_estimators=100, max_depth=20, min_samples_leaf=2,
    bootstrap=True, random_state=42, n_jobs=-1
)
rf_raw_all.fit(X_raw_all, y_raw_all)

clean_mdi = [round(float(v), 4) for v in rf_final.feature_importances_]
raw_mdi = [round(float(v), 4) for v in rf_raw_all.feature_importances_]

sample_perm = df_clean.sample(n=min(5000, len(df_clean)), random_state=42)
perm_res = permutation_importance(
    rf_final, sample_perm[fitur_kolom], sample_perm[target_kolom],
    n_repeats=5, random_state=42, n_jobs=-1
)
perm_means = [round(float(v), 4) for v in perm_res.importances_mean]
perm_stds = [round(float(v), 4) for v in perm_res.importances_std]

feat_display_names = ['Umur (bln)', 'Tinggi (cm)', 'Berat (kg)', 'Jenis Kelamin']
feat_col_idx = [1, 3, 2, 0]

clean_imp_ordered = [clean_mdi[i] for i in feat_col_idx]
raw_imp_ordered = [raw_mdi[i] for i in feat_col_idx]
perm_means_ordered = [perm_means[i] for i in feat_col_idx]
perm_stds_ordered = [perm_stds[i] for i in feat_col_idx]

print("\n--- Bobot Kepentingan Fitur (MDI) ---")
for f, c_val, r_val in zip(feat_display_names, clean_imp_ordered, raw_imp_ordered):
    print(f"  {f:15s} | Data Bersih: {c_val:.4f} ({c_val*100:.1f}%) | Data Mentah: {r_val:.4f} ({r_val*100:.1f}%)")

print("\n" + "=" * 80)
print("5. STRUKTUR METRIK EVALUASI UNTUK FRONTEND & GAMBAR 4-PANEL")
print("=" * 80)

panel_a_details = [
    {
        'model': 'Regresi Linier',
        'mean_r2': round(float(overall_r2_lr.mean()), 4),
        'r2_bbu': round(float(overall_r2_lr[0]), 4),
        'r2_tbu': round(float(overall_r2_lr[1]), 4),
        'r2_bbtb': round(float(overall_r2_lr[2]), 4),
        'rmse': round(float(overall_rmse_lr), 4),
        'mae': round(float(overall_mae_lr), 4)
    },
    {
        'model': 'Decision Tree',
        'mean_r2': round(float(overall_r2_dt.mean()), 4),
        'r2_bbu': round(float(overall_r2_dt[0]), 4),
        'r2_tbu': round(float(overall_r2_dt[1]), 4),
        'r2_bbtb': round(float(overall_r2_dt[2]), 4),
        'rmse': round(float(overall_rmse_dt), 4),
        'mae': round(float(overall_mae_dt), 4)
    },
    {
        'model': 'Temporal Split (2024)',
        'mean_r2': round(float(r2_temp.mean()), 4),
        'r2_bbu': round(float(r2_temp[0]), 4),
        'r2_tbu': round(float(r2_temp[1]), 4),
        'r2_bbtb': round(float(r2_temp[2]), 4),
        'rmse': round(float(rmse_temp), 4),
        'mae': round(float(mae_temp), 4)
    },
    {
        'model': 'Multi-Output RF (Mentah)',
        'mean_r2': round(float(overall_r2_raw.mean()), 4),
        'r2_bbu': round(float(overall_r2_raw[0]), 4),
        'r2_tbu': round(float(overall_r2_raw[1]), 4),
        'r2_bbtb': round(float(overall_r2_raw[2]), 4),
        'rmse': round(float(overall_rmse_raw), 4),
        'mae': round(float(overall_mae_raw), 4)
    },
    {
        'model': 'Kontrol Acak (Setara)',
        'mean_r2': round(float(r2_rand.mean()), 4),
        'r2_bbu': round(float(r2_rand[0]), 4),
        'r2_tbu': round(float(r2_rand[1]), 4),
        'r2_bbtb': round(float(r2_rand[2]), 4),
        'rmse': round(float(rmse_rand), 4),
        'mae': round(float(mae_rand), 4)
    },
    {
        'model': 'Multi-Output RF (Bersih)',
        'mean_r2': round(float(overall_r2_clean.mean()), 4),
        'r2_bbu': round(float(overall_r2_clean[0]), 4),
        'r2_tbu': round(float(overall_r2_clean[1]), 4),
        'r2_bbtb': round(float(overall_r2_clean[2]), 4),
        'rmse': round(float(overall_rmse_clean), 4),
        'mae': round(float(overall_mae_clean), 4)
    }
]

panel_a_data = {
    'title': 'A. Perbandingan Rerata R² 5-Fold GroupKFold (n = 40.026)',
    'subtitle': 'Evaluasi Cross-Validation Longitudinal Berdasarkan Proksi Anak',
    'models': [d['model'] for d in panel_a_details],
    'mean_r2': [d['mean_r2'] for d in panel_a_details],
    'details': panel_a_details
}

panel_b_data = {
    'title': 'B. Bobot Kepentingan Fitur MDI (Gini)',
    'subtitle': f'Data Bersih (n = {len(df_clean):,}) vs. Data Mentah (n = {len(df_raw):,})',
    'features': feat_display_names,
    'clean_importances': clean_imp_ordered,
    'clean_percentages': [f'{v * 100:.1f}%' for v in clean_imp_ordered],
    'raw_importances': raw_imp_ordered,
    'raw_percentages': [f'{v * 100:.1f}%' for v in raw_imp_ordered],
    'permutation_importance': {
        'features': feat_display_names,
        'mean': perm_means_ordered,
        'std': perm_stds_ordered
    }
}

mask_normal_who = (
    (df_raw['Z-score BB/U'].abs() <= 3.0) &
    (df_raw['Z-score TB/U'].abs() <= 3.0) &
    (df_raw['Z-score BB/TB'].abs() <= 3.0)
)
count_normal = int((mask_normal_who & clean_mask).sum())
count_ekstrem = int((clean_mask & ~mask_normal_who).sum())
count_anomali = int((~clean_mask).sum())

panel_c_data = {
    'title': 'C. Stratifikasi & Penyaringan Anomali (n = 40.071)',
    'subtitle': f'Penyaringan WHO 2006 (Tersaring {count_anomali} Baris / {count_anomali/len(df_raw)*100:.2f}%)',
    'total': len(df_raw),
    'categories': [
        'Data Normal (|Z| ≤ 3,0)',
        'Kasus Ekstrem Valid (3,0 < |Z|)',
        'Anomali Tersaring (WHO/Fisik)'
    ],
    'counts': [count_normal, count_ekstrem, count_anomali],
    'percentages': [
        f'{count_normal / len(df_raw) * 100:.1f}%',
        f'{count_ekstrem / len(df_raw) * 100:.1f}%',
        f'{count_anomali / len(df_raw) * 100:.2f}%'
    ],
    'labels': [
        f'{count_normal:,} baris',
        f'{count_ekstrem:,} baris',
        f'{count_anomali:,} baris'
    ],
    'colors': ['#0f766e', '#d97706', '#b91c1c']
}

panel_d_data = {
    'title': 'D. Perbandingan R² per Indikator pada Test Set (n = 40.026)',
    'subtitle': 'Multi-Output RF Murni vs. Hibrida WHO + Multi-Output RF',
    'indicators': ['BB/U (WAZ)', 'TB/U (HAZ)', 'BB/TB (WHZ)'],
    'rf_multi_r2': [round(float(overall_r2_clean[0]), 4), round(float(overall_r2_clean[1]), 4), round(float(overall_r2_clean[2]), 4)],
    'hybrid_r2': [round(float(overall_r2_hybrid[0]), 4), round(float(overall_r2_hybrid[1]), 4), round(float(overall_r2_hybrid[2]), 4)],
    'y_min': 0.940,
    'y_max': 1.000
}

scatter_sample = df_clean.sample(n=min(200, len(df_clean)), random_state=42)
pred_scatter_sample = rf_final.predict(scatter_sample[fitur_kolom])
scatter_data = {
    'BB/U (WAZ)': {
        'actual': [round(float(v), 2) for v in scatter_sample['Z-score BB/U'].values],
        'predicted': [round(float(v), 2) for v in pred_scatter_sample[:, 0]]
    },
    'TB/U (HAZ)': {
        'actual': [round(float(v), 2) for v in scatter_sample['Z-score TB/U'].values],
        'predicted': [round(float(v), 2) for v in pred_scatter_sample[:, 1]]
    },
    'BB/TB (WHZ)': {
        'actual': [round(float(v), 2) for v in scatter_sample['Z-score BB/TB'].values],
        'predicted': [round(float(v), 2) for v in pred_scatter_sample[:, 2]]
    }
}

full_eval_metrics = {
    'evaluation_mode': 'live_test_set',
    'total_raw_records': len(df_raw),
    'total_clean_records': len(df_clean),
    'filtered_anomalies': count_anomali,
    'metrics': {
        'mean_r2': round(float(overall_r2_clean.mean()), 4),
        'rmse': round(overall_rmse_clean, 4),
        'mae': round(overall_mae_clean, 4),
        'medae': round(overall_medae_clean, 4)
    },
    'targets_info': [
        {'name': 'BB/U (WAZ)', 'key': 'Z-score BB/U', 'r2': round(float(overall_r2_clean[0]), 4), 'color': '#4a90e2'},
        {'name': 'TB/U (HAZ)', 'key': 'Z-score TB/U', 'r2': round(float(overall_r2_clean[1]), 4), 'color': '#38b2ac'},
        {'name': 'BB/TB (WHZ)', 'key': 'Z-score BB/TB', 'r2': round(float(overall_r2_clean[2]), 4), 'color': '#ed8936'}
    ],
    'scatter': scatter_data,
    'feature_importance': {
        'features': feat_display_names,
        'importances': clean_imp_ordered,
        'colors': ['#718096', '#1d70b8', '#102a43', '#0e7490']
    },
    'outlier_distribution': panel_c_data,
    'group_kfold': {
        'n_splits': 5,
        'clean_test_size': len(df_clean),
        'raw_test_size': len(df_raw),
        'clean_mean_r2': round(float(overall_r2_clean.mean()), 4),
        'clean_rmse': round(overall_rmse_clean, 4),
        'clean_mae': round(overall_mae_clean, 4),
        'clean_medae': round(overall_medae_clean, 4),
        'raw_mean_r2': round(float(overall_r2_raw.mean()), 4),
        'raw_rmse': round(overall_rmse_raw, 4),
        'raw_mae': round(overall_mae_raw, 4),
        'raw_medae': round(overall_medae_raw, 4)
    },
    'nadeau_bengio_test': {
        'baseline_model': 'Linear Regression',
        'mean_diff_rmse': round(mean_diff, 4),
        'correction_factor_C': round(C_factor, 4),
        't_statistic': round(t_stat, 4),
        'degrees_of_freedom': df_t,
        'p_value': p_val,
        'is_significant': bool(p_val < 0.05)
    },
    'temporal_split': {
        'train_period': '2021-2023',
        'test_period': '2024',
        'n_train': n_temp_tr,
        'n_test': n_temp_te,
        'r2_mean': round(float(r2_temp.mean()), 4),
        'rmse': round(rmse_temp, 4),
        'mae': round(mae_temp, 4),
        'random_control_r2_mean': round(float(r2_rand.mean()), 4),
        'random_control_rmse': round(rmse_rand, 4)
    },
    'clinical_metrics_oof': {
        'severe_wasting': {
            'target': 'WHZ < -3.0 SD',
            'n_cases': int(sw_true.sum()),
            'rf_sensitivity': round(float(sens_rf), 4),
            'rf_specificity': round(float(spec_rf), 4),
            'rf_precision': round(float(prec_rf), 4),
            'rf_f1': round(float(f1_rf), 4),
            'hybrid_safeguard_sensitivity': round(float(sens_hybrid), 4),
            'hybrid_safeguard_specificity': round(float(spec_hybrid), 4)
        },
        'stunting': {
            'target': 'HAZ < -2.0 SD',
            'n_cases': int(stunt_true.sum()),
            'sensitivity': round(float(sens_stunt), 4),
            'specificity': round(float(spec_stunt), 4)
        }
    },
    'panel_a': panel_a_data,
    'panel_b': panel_b_data,
    'panel_c': panel_c_data,
    'panel_d': panel_d_data
}

metrics_json_path = os.path.join(BASE_DIR, 'evaluation_metrics.json')
with open(metrics_json_path, 'w', encoding='utf-8') as f:
    json.dump(full_eval_metrics, f, indent=2, ensure_ascii=False)
print(f"✅ File evaluation_metrics.json berhasil disimpan di {metrics_json_path}")

print("\n" + "=" * 80)
print("6. MENYIMPAN SELURUH ARTEFAK MODEL & DATASET")
print("=" * 80)

joblib.dump(rf_final, os.path.join(BASE_DIR, 'model_rf_multi.pkl'))
joblib.dump(rf_final, os.path.join(BASE_DIR, 'model_multi.pkl'))
joblib.dump(le_jk, os.path.join(BASE_DIR, 'le_jk_multi.pkl'))
joblib.dump(fitur_kolom, os.path.join(BASE_DIR, 'fitur_kolom.pkl'))
joblib.dump(target_kolom, os.path.join(BASE_DIR, 'target_kolom.pkl'))

test_live_sample = test_temp.copy()
joblib.dump(test_live_sample, os.path.join(BASE_DIR, 'df_ml_multi.pkl'))
joblib.dump(pred_temp, os.path.join(BASE_DIR, 'y_pred_multi.pkl'))

joblib.dump(df_clean, os.path.join(BASE_DIR, 'df_ml_clean_full.pkl'))

print("✅ Seluruh artefak .pkl baru berhasil disimpan di backend:")
print("   - model_rf_multi.pkl & model_multi.pkl (Model RF Data Bersih)")
print(f"   - df_ml_clean_full.pkl (Seluruh Data Bersih n = {len(df_clean):,})")
print(f"   - df_ml_multi.pkl (Data Uji Bersih n = {len(test_live_sample):,})")
print("   - le_jk_multi.pkl, fitur_kolom.pkl, target_kolom.pkl")
print("   - df_ml_multi_raw.pkl tetap utuh dan terpisah (n = 40.071)")
print("   - evaluation_metrics.json (Metrik Lengkap 5-Fold GroupKFold, Temporal Split, Nadeau-Bengio, Klinis)")
