import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
parent_dir = os.path.dirname(BASE_DIR)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from main import build_who_data, get_who_params
except ImportError:
    from backend.main import build_who_data, get_who_params

print("=" * 70)
print("1. MEMUAT DATASET & MENERAPKAN PENYARINGAN ANOMALI DUA LAPIS")
print("=" * 70)

def load_or_fetch_raw_data():
    raw_df_path = os.path.join(BASE_DIR, 'df_ml_multi_raw.pkl')
    
    # Cek apakah df_ml_multi_raw.pkl sudah ada dan berisi tepat 40.071 baris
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
            
    # Tarik ulang otomatis 40.071 baris dari database MySQL kaggle (LEFT JOIN 5 tabel)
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
            print(f"✅ Terhubung ke database MySQL kaggle.")
            break
        except Exception:
            continue
            
    if conn is None:
        raise RuntimeError("Gagal terhubung ke MySQL database kaggle!")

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
print(f"Total baris mentah di database: {len(df_raw):,} baris")

# Pastikan tipe data numerik
fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

df_proc = df_raw.copy()
for c in ['Berat (kg)', 'Tinggi (cm)', 'Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']:
    df_proc[c] = pd.to_numeric(df_proc[c], errors='coerce')

# Encoding jenis kelamin jika belum numerik
le_jk = LabelEncoder()
if df_proc['JK'].dtype == object or isinstance(df_proc['JK'].iloc[0], str):
    df_proc['JK'] = le_jk.fit_transform(df_proc['JK'].astype(str))
else:
    le_jk.classes_ = np.array(['F', 'M'])

# Layer 1: Filter Biologis WHO (|Z| <= 5.0 SD)
mask_who = (
    (df_proc['Z-score BB/U'].abs() <= 5.0) &
    (df_proc['Z-score TB/U'].abs() <= 5.0) &
    (df_proc['Z-score BB/TB'].abs() <= 5.0)
)
n_layer1_filtered = (~mask_who).sum()
df_l1 = df_proc[mask_who]
print(f"Layer 1 (Biologis WHO |Z| <= 5.0 SD) menyaring: {n_layer1_filtered} baris")
print(f"   (Termasuk index 14394 [WHZ 999.99] dan index 26336 [BB 91.0 kg])")

# Layer 2: Filter Kelayakan Fisik Balita (0-60 bulan)
bb = df_l1['Berat (kg)']
tb = df_l1['Tinggi (cm)']
usia = df_l1['Umur (bln)']
mask_fisik_l1 = (
    (bb >= 1.5) & (bb <= 35.0) &
    (tb >= 38.0) & (tb <= 130.0) &
    ~((usia <= 6) & (bb > 15.0))
)
n_layer2_filtered = (~mask_fisik_l1).sum()
df_clean = df_l1[mask_fisik_l1].copy()
print(f"Layer 2 (Kelayakan Fisik Balita) menyaring: {n_layer2_filtered} baris")
print(f"   (Menangkap id_pendataan = 40035: bayi 0 bulan, BB 28.0 kg, TB 48.0 cm)")

total_filtered = len(df_raw) - len(df_clean)
pct_filtered = (total_filtered / len(df_raw)) * 100
print(f"Total baris bersih: {len(df_clean):,} baris (total tersaring: {total_filtered} baris / {pct_filtered:.2f}%)")

# =====================================================================
# HITUNG PANEL C: STRATIFIKASI & PENYARINGAN ANOMALI (n = 40.071 NYATA)
# =====================================================================
bb_all = df_proc['Berat (kg)']
tb_all = df_proc['Tinggi (cm)']
usia_all = df_proc['Umur (bln)']
mask_fisik_all = (
    (bb_all >= 1.5) & (bb_all <= 35.0) &
    (tb_all >= 38.0) & (tb_all <= 130.0) &
    ~((usia_all <= 6) & (bb_all > 15.0))
)
mask_normal_who = (
    (df_proc['Z-score BB/U'].abs() <= 3.0) &
    (df_proc['Z-score TB/U'].abs() <= 3.0) &
    (df_proc['Z-score BB/TB'].abs() <= 3.0)
)
count_normal = int((mask_normal_who & mask_fisik_all).sum())
count_ekstrem = int((mask_who & mask_fisik_all & ~mask_normal_who).sum())
count_anomali = int((~(mask_who & mask_fisik_all)).sum())
total_raw_rows = len(df_raw)

panel_c_data = {
    'title': 'C. Stratifikasi & Penyaringan Anomali (n = 40.071)',
    'subtitle': 'Filter Dua Lapis (Tersaring 263 Baris / 0,66%)',
    'total': total_raw_rows,
    'categories': [
        'Data Normal (|Z| ≤ 3,0)',
        'Kasus Ekstrem (3,0 < |Z| ≤ 5,0)',
        'Anomali Tersaring (|Z| > 5,0 / Fisik)'
    ],
    'counts': [count_normal, count_ekstrem, count_anomali],
    'percentages': [
        f'{count_normal / total_raw_rows * 100:.1f}%',
        f'{count_ekstrem / total_raw_rows * 100:.1f}%',
        f'{count_anomali / total_raw_rows * 100:.1f}%'
    ],
    'labels': [
        f'{count_normal:,} baris',
        f'{count_ekstrem:,} baris',
        f'{count_anomali:,} baris'
    ],
    'colors': ['#0f766e', '#d97706', '#b91c1c']
}
print(f"Panel C Stratifikasi: Normal={count_normal:,}, Ekstrem={count_ekstrem:,}, Tersaring={count_anomali:,}")

# Train / Test Split 80:20 (random_state=42)
train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)
print(f"Split Data 80:20 -> Train: {len(train_df):,} baris | Test: {len(test_df):,} baris")

X_train, y_train = train_df[fitur_kolom], train_df[target_kolom]
X_test, y_test = test_df[fitur_kolom], test_df[target_kolom]

print("\n" + "=" * 70)
print("2. TRAINING MULTI-OUTPUT RANDOM FOREST PADA DATA BERSIH & DATA MENTAH")
print("=" * 70)

# Model Utama: Data Bersih
rf_multi = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_multi.fit(X_train, y_train)
print("✅ Multi-Output Random Forest Regressor (Data Bersih) berhasil dilatih!")

# Feature Importance MDI Data Bersih
clean_mdi = [round(float(v), 4) for v in rf_multi.feature_importances_]
print("\n--- Feature Importance (MDI) Data Bersih (n = 31.846) ---")
for col, imp in zip(fitur_kolom, clean_mdi):
    print(f"  {col:15s}: {imp:.4f} ({imp * 100:.1f}%)")

# Model Pembanding Nyata: Data Mentah ber-outlier (n = 40.071)
print("\nMelatih model pembanding pada Data Mentah ber-outlier (n = 40.071)...")
df_raw_proc = df_proc.dropna(subset=fitur_kolom + target_kolom)
X_raw = df_raw_proc[fitur_kolom]
y_raw = df_raw_proc[target_kolom]
rf_raw = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_raw.fit(X_raw, y_raw)
raw_mdi = [round(float(v), 4) for v in rf_raw.feature_importances_]
print("--- Feature Importance (MDI) Data Mentah (n = 40.071) ---")
for col, imp in zip(fitur_kolom, raw_mdi):
    print(f"  {col:15s}: {imp:.4f} ({imp * 100:.1f}%)")

# Permutation Importance pada Test Set
print("\n--- Permutation Importance pada Test Set (n_repeats=5, random_state=42) ---")
perm_imp = permutation_importance(rf_multi, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
perm_means = [round(float(v), 4) for v in perm_imp.importances_mean]
perm_stds = [round(float(v), 4) for v in perm_imp.importances_std]
for col, mean, std in zip(fitur_kolom, perm_means, perm_stds):
    print(f"  {col:15s}: {mean:.4f} ± {std:.4f}")

# Format Fitur untuk Tampilan Panel B
feat_display_names = ['Umur (bln)', 'Tinggi (cm)', 'Berat (kg)', 'Jenis Kelamin']
feat_col_map = {'Umur (bln)': 1, 'Tinggi (cm)': 3, 'Berat (kg)': 2, 'Jenis Kelamin': 0}

clean_importances_ordered = [clean_mdi[feat_col_map[f]] for f in feat_display_names]
raw_importances_ordered = [raw_mdi[feat_col_map[f]] for f in feat_display_names]
perm_means_ordered = [perm_means[feat_col_map[f]] for f in feat_display_names]
perm_stds_ordered = [perm_stds[feat_col_map[f]] for f in feat_display_names]

panel_b_data = {
    'title': 'B. Bobot Kepentingan Fitur MDI (Gini)',
    'subtitle': 'Data Bersih (n = 31.846) vs. Data Mentah (n = 40.071)',
    'features': feat_display_names,
    'clean_importances': clean_importances_ordered,
    'clean_percentages': [f'{v * 100:.1f}%' for v in clean_importances_ordered],
    'raw_importances': raw_importances_ordered,
    'raw_percentages': [f'{v * 100:.1f}%' for v in raw_importances_ordered],
    'permutation_importance': {
        'features': feat_display_names,
        'mean': perm_means_ordered,
        'std': perm_stds_ordered
    }
}

print("\n" + "=" * 70)
print("3. BENCHMARK 6 MODEL PEMBANDING PADA DATA UJI BERSIH (n = 7.962)")
print("=" * 70)

# Gunakan tabel referensi WHO 61-bulan yang sama persis dengan build_who_data() di main.py
who_data = build_who_data()

# Prediksi model-model pembanding
pred_rf_multi = rf_multi.predict(X_test)

# 1. Regresi Linier
lr_model = LinearRegression().fit(X_train, y_train)
pred_lr = lr_model.predict(X_test)

# 2. Polinomial (d=2)
poly_model = Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression())]).fit(X_train, y_train)
pred_poly = poly_model.predict(X_test)

# 3. Decision Tree
dt_model = DecisionTreeRegressor(random_state=42).fit(X_train, y_train)
pred_dt = dt_model.predict(X_test)

# 4. Multi-Output RF (pred_rf_multi)

# 5. Hibrida WHO + RF
pred_hybrid = np.zeros_like(pred_rf_multi)
for idx, (_, r) in enumerate(test_df.iterrows()):
    jk_key = 'L' if (r['JK'] == 1 or r['JK'] == 'M' or r['JK'] == 'L') else 'P'
    age = float(r['Umur (bln)'])
    table = who_data[jk_key]
    mean_bb = float(np.interp(age, table['ages'], table['mean_bb']))
    sd_bb = float(np.interp(age, table['ages'], table['sd_bb']))
    mean_tb = float(np.interp(age, table['ages'], table['mean_tb']))
    sd_tb = float(np.interp(age, table['ages'], table['sd_tb']))

    pred_hybrid[idx, 0] = (float(r['Berat (kg)']) - mean_bb) / sd_bb if sd_bb > 0 else 0.0
    pred_hybrid[idx, 1] = (float(r['Tinggi (cm)']) - mean_tb) / sd_tb if sd_tb > 0 else 0.0
    pred_hybrid[idx, 2] = pred_rf_multi[idx, 2]

# 6. Single-Output RF (3 model x 100 pohon)
pred_rf_single = np.zeros_like(pred_rf_multi)
for i in range(3):
    rf_single = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train.iloc[:, i])
    pred_rf_single[:, i] = rf_single.predict(X_test)

# Urutan 6 model sesuai JPIT
benchmark_dict = {
    'Regresi Linier': pred_lr,
    'Polinomial (d=2)': pred_poly,
    'Decision Tree': pred_dt,
    'Multi-Output RF': pred_rf_multi,
    'Hibrida WHO+RF': pred_hybrid,
    'Single-Output RF': pred_rf_single
}

print(f"{'Model':<22} | {'Mean R²':<8} | {'BB/U R²':<8} | {'TB/U R²':<8} | {'BB/TB R²':<8} | {'RMSE':<8} | {'MAE':<8}")
print("-" * 88)
y_test_vals = y_test.values.astype(float)
panel_a_models = []
panel_a_mean_r2 = []
panel_a_details = []

for name, preds in benchmark_dict.items():
    r2_0 = float(r2_score(y_test_vals[:, 0], preds[:, 0]))
    r2_1 = float(r2_score(y_test_vals[:, 1], preds[:, 1]))
    r2_2 = float(r2_score(y_test_vals[:, 2], preds[:, 2]))
    m_r2 = float(np.mean([r2_0, r2_1, r2_2]))
    rmse_val = float(np.sqrt(mean_squared_error(y_test_vals, preds)))
    mae_val = float(mean_absolute_error(y_test_vals, preds))

    panel_a_models.append(name)
    panel_a_mean_r2.append(round(m_r2, 4))
    panel_a_details.append({
        'model': name,
        'mean_r2': round(m_r2, 4),
        'r2_bbu': round(r2_0, 4),
        'r2_tbu': round(r2_1, 4),
        'r2_bbtb': round(r2_2, 4),
        'rmse': round(rmse_val, 4),
        'mae': round(mae_val, 4)
    })
    print(f"{name:<22} | {m_r2:<8.4f} | {r2_0:<8.4f} | {r2_1:<8.4f} | {r2_2:<8.4f} | {rmse_val:<8.4f} | {mae_val:<8.4f}")

panel_a_data = {
    'title': 'A. Perbandingan Rerata R² Uji Terpisah (n = 7.962)',
    'subtitle': 'Evaluasi 6 Model Prediksi Status Gizi Balita',
    'models': panel_a_models,
    'mean_r2': panel_a_mean_r2,
    'details': panel_a_details
}

# =====================================================================
# HITUNG PANEL D: PERBANDINGAN R² PER INDIKATOR (n = 7.962)
# =====================================================================
# Multi-Output RF Murni vs. Hibrida WHO + Multi-Output RF
rf_bbu_r2 = round(float(r2_score(y_test_vals[:, 0], pred_rf_multi[:, 0])), 4)
rf_tbu_r2 = round(float(r2_score(y_test_vals[:, 1], pred_rf_multi[:, 1])), 4)
rf_bbtb_r2 = round(float(r2_score(y_test_vals[:, 2], pred_rf_multi[:, 2])), 4)

hyb_bbu_r2 = round(float(r2_score(y_test_vals[:, 0], pred_hybrid[:, 0])), 4)
hyb_tbu_r2 = round(float(r2_score(y_test_vals[:, 1], pred_hybrid[:, 1])), 4)
hyb_bbtb_r2 = round(float(r2_score(y_test_vals[:, 2], pred_hybrid[:, 2])), 4)

panel_d_data = {
    'title': 'D. Perbandingan R² per Indikator pada Data Uji (n = 7.962)',
    'subtitle': 'Multi-Output RF Murni vs. Hibrida WHO + Multi-Output RF',
    'indicators': ['BB/U (WAZ)', 'TB/U (HAZ)', 'BB/TB (WHZ)'],
    'rf_multi_r2': [rf_bbu_r2, rf_tbu_r2, rf_bbtb_r2],
    'hybrid_r2': [hyb_bbu_r2, hyb_tbu_r2, hyb_bbtb_r2],
    'y_min': 0.945,
    'y_max': 0.995
}
print("\n--- Panel D: R² per Indikator ---")
print(f"  BB/U  : Multi-Output RF = {rf_bbu_r2:.4f} | Hibrida = {hyb_bbu_r2:.4f}")
print(f"  TB/U  : Multi-Output RF = {rf_tbu_r2:.4f} | Hibrida = {hyb_tbu_r2:.4f}")
print(f"  BB/TB : Multi-Output RF = {rf_bbtb_r2:.4f} | Hibrida = {hyb_bbtb_r2:.4f}")

# Simpan seluruh struktur metrik nyata ke evaluation_metrics.json
full_eval_metrics = {
    'panel_a': panel_a_data,
    'panel_b': panel_b_data,
    'panel_c': panel_c_data,
    'panel_d': panel_d_data,
    'metrics': {
        'mean_r2': panel_a_details[4]['mean_r2'], # Hibrida WHO+RF
        'rmse': panel_a_details[4]['rmse'],
        'mae': panel_a_details[4]['mae']
    }
}

metrics_json_path = os.path.join(BASE_DIR, 'evaluation_metrics.json')
with open(metrics_json_path, 'w', encoding='utf-8') as f:
    json.dump(full_eval_metrics, f, indent=2, ensure_ascii=False)
print(f"\n✅ File evaluation_metrics.json berhasil disimpan di {metrics_json_path}")

print("\n" + "=" * 70)
print("4. MENYIMPAN SELURUH ARTEFAK .PKL BERSIH")
print("=" * 70)

# Simpan artefak bersih
joblib.dump(rf_multi, os.path.join(BASE_DIR, 'model_rf_multi.pkl'))
joblib.dump(rf_multi, os.path.join(BASE_DIR, 'model_multi.pkl'))
joblib.dump(le_jk, os.path.join(BASE_DIR, 'le_jk_multi.pkl'))
joblib.dump(fitur_kolom, os.path.join(BASE_DIR, 'fitur_kolom.pkl'))
joblib.dump(target_kolom, os.path.join(BASE_DIR, 'target_kolom.pkl'))

# Simpan df_ml_multi.pkl sebagai himpunan uji bersih (7.962 baris) & prediksi hibrida
joblib.dump(test_df, os.path.join(BASE_DIR, 'df_ml_multi.pkl'))
joblib.dump(pred_hybrid, os.path.join(BASE_DIR, 'y_pred_multi.pkl'))

# Simpan juga seluruh data bersih untuk referensi
joblib.dump(df_clean, os.path.join(BASE_DIR, 'df_ml_clean_full.pkl'))

print("✅ Seluruh artefak .pkl baru berhasil disimpan di folder backend:")
print("   - model_rf_multi.pkl & model_multi.pkl (Model RF Data Bersih)")
print("   - df_ml_multi.pkl (Data Uji Bersih n = 7,962)")
print("   - y_pred_multi.pkl (Prediksi Hibrida Data Uji n = 7,962)")
print("   - le_jk_multi.pkl, fitur_kolom.pkl, target_kolom.pkl")
print("   - df_ml_clean_full.pkl (Seluruh Data Bersih n = 39,808)")
print("   - df_ml_multi_raw.pkl tetap utuh dan terlindungi (n = 40,071)")
print("   - evaluation_metrics.json (Data Nyata Lengkap 4 Panel Gambar 3 JPIT)")
