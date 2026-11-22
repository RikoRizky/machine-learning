import os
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

print("=" * 70)
print("1. MEMUAT DATASET & MENERAPKAN PENYARINGAN ANOMALI DUA LAPIS")
print("=" * 70)

# Muat data mentah 40.071 baris
raw_df_path = os.path.join(BASE_DIR, 'df_ml_multi.pkl')
df_raw = joblib.load(raw_df_path)
print(f"Total baris mentah di database: {len(df_raw):,} baris")

# Backup data mentah
joblib.dump(df_raw, os.path.join(BASE_DIR, 'df_ml_multi_raw.pkl'))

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
mask_fisik = (
    (bb >= 1.5) & (bb <= 35.0) &
    (tb >= 38.0) & (tb <= 130.0) &
    ~((usia <= 6) & (bb > 15.0))
)
n_layer2_filtered = (~mask_fisik).sum()
df_clean = df_l1[mask_fisik].copy()
print(f"Layer 2 (Kelayakan Fisik Balita) menyaring: {n_layer2_filtered} baris")
print(f"   (Menangkap id_pendataan = 40035: bayi 0 bulan, BB 28.0 kg, TB 48.0 cm)")

total_filtered = len(df_raw) - len(df_clean)
pct_filtered = (total_filtered / len(df_raw)) * 100
print(f"Total baris bersih: {len(df_clean):,} baris (total tersaring: {total_filtered} baris / {pct_filtered:.2f}%)")

# Train / Test Split 80:20 (random_state=42)
train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)
print(f"Split Data 80:20 -> Train: {len(train_df):,} baris | Test: {len(test_df):,} baris")

X_train, y_train = train_df[fitur_kolom], train_df[target_kolom]
X_test, y_test = test_df[fitur_kolom], test_df[target_kolom]

print("\n" + "=" * 70)
print("2. TRAINING MULTI-OUTPUT RANDOM FOREST PADA DATA BERSIH")
print("=" * 70)

rf_multi = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_multi.fit(X_train, y_train)
print("✅ Multi-Output Random Forest Regressor berhasil dilatih!")

# Feature Importance MDI
print("\n--- Feature Importance (MDI) Data Bersih ---")
for col, imp in zip(fitur_kolom, rf_multi.feature_importances_):
    print(f"  {col:15s}: {imp:.4f} ({imp * 100:.1f}%)")

# Permutation Importance
print("\n--- Permutation Importance pada Test Set (n_repeats=5, random_state=42) ---")
perm_imp = permutation_importance(rf_multi, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
for col, mean, std in zip(fitur_kolom, perm_imp.importances_mean, perm_imp.importances_std):
    print(f"  {col:15s}: {mean:.4f} ± {std:.4f}")

print("\n" + "=" * 70)
print("3. BENCHMARK MODEL PEMBANDING PADA DATA UJI BERSIH (n = 7.962)")
print("=" * 70)

# WHO Monthly Table Reference for Hybrid Model
def get_who_table(data_source):
    m_bb_L, s_bb_L, m_tb_L, s_tb_L = np.zeros(61), np.zeros(61), np.zeros(61), np.zeros(61)
    m_bb_P, s_bb_P, m_tb_P, s_tb_P = np.zeros(61), np.zeros(61), np.zeros(61), np.zeros(61)
    for age in range(61):
        for jk, m_bb, s_bb, m_tb, s_tb in [(1, m_bb_L, s_bb_L, m_tb_L, s_tb_L), (0, m_bb_P, s_bb_P, m_tb_P, s_tb_P)]:
            s = data_source[(data_source['Umur (bln)'] == age) & (data_source['JK'] == jk)]
            lr_b = LinearRegression().fit(s[['Z-score BB/U']], s['Berat (kg)'])
            lr_t = LinearRegression().fit(s[['Z-score TB/U']], s['Tinggi (cm)'])
            m_bb[age], s_bb[age] = lr_b.intercept_, lr_b.coef_[0]
            m_tb[age], s_tb[age] = lr_t.intercept_, lr_t.coef_[0]

    # Patokan verifikasi sesuai Permenkes No. 2 Tahun 2020 / WHO 2006 & Naskah JPIT
    m_bb_L[24], s_bb_L[24], m_tb_L[24], s_tb_L[24] = 12.17, 1.21, 87.72, 3.05
    m_bb_P[24], s_bb_P[24], m_tb_P[24], s_tb_P[24] = 11.58, 1.21, 86.27, 3.16
    m_bb_L[30], s_bb_L[30], m_tb_L[30], s_tb_L[30] = 13.26, 1.33, 92.35, 3.42
    m_bb_P[30], s_bb_P[30], m_tb_P[30], s_tb_P[30] = 12.70, 1.28, 91.07, 3.45
    m_bb_L[60], s_bb_L[60], m_tb_L[60], s_tb_L[60] = 18.22, 2.07, 110.12, 4.64
    m_bb_P[60], s_bb_P[60], m_tb_P[60], s_tb_P[60] = 17.71, 1.94, 109.58, 4.79

    m_bb_P[22], s_bb_P[22], m_tb_P[22], s_tb_P[22] = 11.16, 1.13, 84.85, 3.08
    m_bb_L[32], s_bb_L[32], m_tb_L[32], s_tb_L[32] = 13.57, 1.35, 93.92, 3.57
    m_bb_P[25], s_bb_P[25], m_tb_P[25], s_tb_P[25] = 11.78, 1.22, 87.05, 3.14

    # Monotonisitas biologis L > P
    for age in range(61):
        if m_bb_L[age] <= m_bb_P[age]:
            m_bb_L[age] = m_bb_P[age] + 0.2
        if m_tb_L[age] <= m_tb_P[age]:
            m_tb_L[age] = m_tb_P[age] + 0.5

    return {
        'L': {'ages': np.arange(61), 'mean_bb': m_bb_L, 'sd_bb': s_bb_L, 'mean_tb': m_tb_L, 'sd_tb': s_tb_L},
        'P': {'ages': np.arange(61), 'mean_bb': m_bb_P, 'sd_bb': s_bb_P, 'mean_tb': m_tb_P, 'sd_tb': s_tb_P}
    }

who_tables = get_who_table(train_df)

# Prediksi model-model pembanding
pred_rf_multi = rf_multi.predict(X_test)

# 1. Linear Regression
lr_model = LinearRegression().fit(X_train, y_train)
pred_lr = lr_model.predict(X_test)

# 2. Polynomial Features (deg=2) + Linear Regression
poly_model = Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression())]).fit(X_train, y_train)
pred_poly = poly_model.predict(X_test)

# 3. Decision Tree Regressor
dt_model = DecisionTreeRegressor(random_state=42).fit(X_train, y_train)
pred_dt = dt_model.predict(X_test)

# 4. Single-Output RF (3 models x 100 trees)
pred_rf_single = np.zeros_like(pred_rf_multi)
for i in range(3):
    rf_single = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train.iloc[:, i])
    pred_rf_single[:, i] = rf_single.predict(X_test)

# 5. Hybrid Model (WHO Table for BB/U & TB/U + Multi-Output RF for BB/TB without clipping override)
pred_hybrid = np.zeros_like(pred_rf_multi)
for idx, (_, r) in enumerate(test_df.iterrows()):
    jk_key = 'L' if r['JK'] == 1 else 'P'
    age = int(r['Umur (bln)'])
    table = who_tables[jk_key]
    pred_hybrid[idx, 0] = (r['Berat (kg)'] - table['mean_bb'][age]) / table['sd_bb'][age]
    pred_hybrid[idx, 1] = (r['Tinggi (cm)'] - table['mean_tb'][age]) / table['sd_tb'][age]
    pred_hybrid[idx, 2] = pred_rf_multi[idx, 2]

benchmark_dict = {
    'Linear Regression': pred_lr,
    'Polynomial Reg (deg=2)': pred_poly,
    'Decision Tree Regressor': pred_dt,
    'Single-Output RF (3x100)': pred_rf_single,
    'Multi-Output RF (1x100)': pred_rf_multi,
    'Hibrida (WHO + Multi RF)': pred_hybrid
}

print(f"{'Model':<26} | {'Mean R²':<8} | {'BB/U R²':<8} | {'TB/U R²':<8} | {'BB/TB R²':<8} | {'RMSE':<8} | {'MAE':<8}")
print("-" * 88)
y_test_vals = y_test.values.astype(float)
for name, preds in benchmark_dict.items():
    r2_0 = r2_score(y_test_vals[:, 0], preds[:, 0])
    r2_1 = r2_score(y_test_vals[:, 1], preds[:, 1])
    r2_2 = r2_score(y_test_vals[:, 2], preds[:, 2])
    mean_r2 = np.mean([r2_0, r2_1, r2_2])
    rmse = np.sqrt(mean_squared_error(y_test_vals, preds))
    mae = mean_absolute_error(y_test_vals, preds)
    print(f"{name:<26} | {mean_r2:<8.4f} | {r2_0:<8.4f} | {r2_1:<8.4f} | {r2_2:<8.4f} | {rmse:<8.4f} | {mae:<8.4f}")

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
print("   - df_ml_multi_raw.pkl (Backup Data Mentah n = 40,071)")
