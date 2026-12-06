# LAPORAN AUDIT SISTEM MACHINE LEARNING & BACKEND FLASK API
**Proyek:** Sistem Skrining Status Gizi Balita (`stunting-app`)  
**Cakupan Audit:** Seluruh kode sumber backend, skrip training, notebook eksplorasi, artefak model, pengujian otomatis, dan konfigurasi integrasi frontend (read-only audit tanpa mengubah kode).  
**Tanggal Audit:** 6 Desember 2026

---

## 1. Struktur Proyek & Versi Library

### 1.1 Daftar File Penting di Workspace
Berdasarkan inspeksi langsung direktori `/Users/rikorizky/stunting-app`:

| Kategori | Path File | Ukuran / Bentuk | Peran Faktual dalam Kode |
| :--- | :--- | :--- | :--- |
| **Backend Flask API** | [backend/main.py](file:///Users/rikorizky/stunting-app/backend/main.py) | 654 baris (26.219 B) | Server REST API Flask (`port=5001`) dengan 4 endpoint (`/health`, `/predict`, `/save`, `/evaluation`) dan generator grafik PNG base64. |
| **Mesin WHO LMS & Triase** | [backend/who_lms.py](file:///Users/rikorizky/stunting-app/backend/who_lms.py) | 355 baris (14.223 B) | Modul perhitungan Z-score resmi WHO 2006 LMS, normalisasi gender, umur eksak berbasis hari, gerbang plausibilitas, klasifikasi PMK No. 2/2020, dan triase 6 tingkat. |
| **Tabel Referensi WHO** | [backend/wgsData.csv](file:///Users/rikorizky/stunting-app/backend/wgsData.csv) | 1.747 baris (62.385 B) | Tabel LMS WHO 2006 (`indicator`, `sex`, `given`, `l`, `m`, `s`): `wfa` & `hfa` (0–60 bln, 61 titik × 2 sex) dan `wfh` (45,0–120,0 cm step 0,1 cm, 751 titik × 2 sex) → total 1.746 baris data. |
| **Skrip Training Aktif** | [backend/retrain.py](file:///Users/rikorizky/stunting-app/backend/retrain.py) | 729 baris (29.413 B) | Pipeline audit data, penyaringan WHO 2006, `GroupKFold` 5-fold, uji-t Nadeau–Bengio, temporal split vs kontrol acak, pelatihan RF final, dan ekspor `.pkl` + JSON metrik. |
| **Notebook Historis** | [backend/basisdata.ipynb](file:///Users/rikorizky/stunting-app/backend/basisdata.ipynb) | 19 cell (2.433.035 B) | Notebook eksplorasi & iterasi awal (SQL join, EDA, RF Classifier, KMeans, kalibrasi OLS 61 bulan, Multi-Output RF versi awal). |
| **Model RF Utama** | [backend/model_rf_multi.pkl](file:///Users/rikorizky/stunting-app/backend/model_rf_multi.pkl) | 188.500.881 B | `RandomForestRegressor` (scikit-learn) 4 fitur → 3 output Z-score, dilatih pada `n = 40.026` baris bersih. |
| **Salinan Model RF** | [backend/model_multi.pkl](file:///Users/rikorizky/stunting-app/backend/model_multi.pkl) | 188.500.881 B | Duplikat identik `rf_final` sebagai path fallback kedua jika `model_rf_multi.pkl` tidak ditemukan. |
| **Artefak Metadata ML** | [backend/le_jk_multi.pkl](file:///Users/rikorizky/stunting-app/backend/le_jk_multi.pkl), [backend/fitur_kolom.pkl](file:///Users/rikorizky/stunting-app/backend/fitur_kolom.pkl), [backend/target_kolom.pkl](file:///Users/rikorizky/stunting-app/backend/target_kolom.pkl) | 335 B, 61 B, 62 B | `LabelEncoder` (`classes_ = ['F', 'M']`), daftar kolom fitur (`['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']`), dan daftar target (`['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']`). |
| **Artefak Dataset Cache** | [backend/df_ml_multi_raw.pkl](file:///Users/rikorizky/stunting-app/backend/df_ml_multi_raw.pkl) | `(40071, 17)` (8,5 MB) | Cache mentah hasil JOIN 5 tabel MySQL (`40.071` baris, 17 kolom). |
| **Dataset Bersih Lengkap** | [backend/df_ml_clean_full.pkl](file:///Users/rikorizky/stunting-app/backend/df_ml_clean_full.pkl) | `(40026, 23)` (9,6 MB) | Seluruh rekaman lolos filter WHO 2006 + batas fisik (`40.026` baris) beserta kolom turunan (`Umur_Eksak`, `JK_enc`, `child_proxy`, `year`, dll.). |
| **Subset Uji & Prediksi** | [backend/df_ml_multi.pkl](file:///Users/rikorizky/stunting-app/backend/df_ml_multi.pkl), [backend/y_pred_multi.pkl](file:///Users/rikorizky/stunting-app/backend/y_pred_multi.pkl) | `(31709, 23)`, `(31709, 3)` | Subset uji temporal tahun 2024 (`test_temp`) dan matriks `float64` prediksi model temporal (`pred_temp`). |
| **Output Metrik JSON** | [backend/evaluation_metrics.json](file:///Users/rikorizky/stunting-app/backend/evaluation_metrics.json) | 1.534 baris (24.532 B) | Hasil metrik live (`5-fold GroupKFold`, Nadeau–Bengio, temporal split, klinis OOF, 4-panel chart data, dan 200 titik scatter). |
| **Unit Test Suite** | [tests/test_screening_system.py](file:///Users/rikorizky/stunting-app/tests/test_screening_system.py) | 284 baris (13.024 B) | Suite `unittest` (8 kasus uji: kasus normal, log 582, baris 40035, triase 6 tingkat, varian gender, umur eksak, 4 endpoint, fallback saat `.pkl` dihapus). |
| **Frontend & Proxy** | [vite.config.js](file:///Users/rikorizky/stunting-app/vite.config.js), [src/PredictionForm.jsx](file:///Users/rikorizky/stunting-app/src/PredictionForm.jsx), [src/ResultDisplay.jsx](file:///Users/rikorizky/stunting-app/src/ResultDisplay.jsx), [src/EvaluationCharts.jsx](file:///Users/rikorizky/stunting-app/src/EvaluationCharts.jsx) | React + Vite | Frontend mem-proxy `/evaluation`, `/predict`, `/save` ke `http://localhost:5001`. |

> **Catatan:** Tidak terdapat file `requirements.txt`, `pyproject.toml`, maupun file dump `.sql` di dalam direktori workspace.

### 1.2 Versi Python & Library Terpasang
Berdasarkan pemeriksaan environment Python aktif (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`):

| Komponen / Paket | Versi Terpasang |
| :--- | :--- |
| **Python** | `3.14.3` (Clang 16.0.0) |
| **scikit-learn** | `1.9.0` |
| **pandas** | `3.0.3` |
| **numpy** | `2.4.6` |
| **Flask** | `3.1.3` |
| **flask-cors** | `6.0.5` |
| **scipy** | `1.17.1` |
| **joblib** | `1.5.3` |
| **mysql-connector-python** | `9.7.0` |
| **matplotlib** | `3.11.0` |

---

## 2. Sumber Data & Preprocessing

### 2.1 Sumber Data & Tabel
1. **Basis Data MySQL (`database='kaggle'`):**
   - Skrip [backend/retrain.py](file:///Users/rikorizky/stunting-app/backend/retrain.py#L49-L131) (dan Cell 1 [backend/basisdata.ipynb](file:///Users/rikorizky/stunting-app/backend/basisdata.ipynb)) menarik data dari **5 tabel historis**: `Pendataan`, `Anak`, `Wilayah`, `Puskesmas`, dan `Posyandu`, lalu menggabungkannya dengan `LEFT JOIN` berantai berbasis `df_pendataan`:
     - `Pendataan.Anak_id_anak` $\rightarrow$ `Anak.id_anak`
     - `Pendataan.Wilayah_id_wilayah` $\rightarrow$ `Wilayah.id_wilayah`
     - `Pendataan.Puskesmas_id_puskesmas` $\rightarrow$ `Puskesmas.id_puskesmas`
     - `Pendataan.Posyandu_id_posyandu` $\rightarrow$ `Posyandu.id_posyandu`
   - **Cache Lokal:** Jika `backend/df_ml_multi_raw.pkl` sudah ada dan memiliki tepat `40.071` baris, `load_or_fetch_raw_data()` langsung memuat file `.pkl` tersebut tanpa mengulang kueri MySQL.
   - **Jumlah Baris Mentah:** **40.071 baris** (17 kolom setelah seleksi & rename).
   - **Tabel Terpisah:** Tabel `ml` tidak digabung saat training dan berdiri terpisah tanpa foreign key untuk pencatatan prediksi API (`POST /save`).

### 2.2 Aturan Pembersihan & Filter Outlier Persis di Kode
Di dalam pipeline aktif [backend/retrain.py](file:///Users/rikorizky/stunting-app/backend/retrain.py#L136-L197):

1. **Penanganan Nilai Kosong Posyandu:**
   ```python
   df_raw['Posyandu'] = df_raw['Posyandu'].fillna('Tidak Diketahui').replace('', 'Tidak Diketahui')
   ```
   Tercatat tepat **354 baris** dengan nilai kosong (`''`) dipertahankan dan diubah menjadi kategori `"Tidak Diketahui"`.
2. **Konversi Numerik Target & Antropometri:**
   `pd.to_numeric(..., errors='coerce')` diterapkan pada `'Berat (kg)'`, `'Tinggi (cm)'`, `'Z-score BB/U'`, `'Z-score TB/U'`, `'Z-score BB/TB'`.
3. **Filter Aktif (WHO 2006 Plausibility Flags + Batas Fisik Balita):**
   ```python
   clean_mask = (
       (waz >= -6.0) & (waz <= 5.0) &
       (haz >= -6.0) & (haz <= 6.0) &
       (whz >= -5.0) & (whz <= 5.0) &
       (bb >= 1.5) & (bb <= 35.0) &
       (tb >= 38.0) & (tb <= 130.0) &
       ~((age <= 6.0) & (bb > 15.0))
   )
   ```
   - **Jumlah Baris Bersih:** **40.026 baris** (`assert n_clean == 40026`).
   - **Jumlah Baris Tersaring:** **45 baris** (`assert n_filtered == 45`).
   - **Pembanding Filter Lama di Kode (`old_mask` di `retrain.py` & Cell 7 `basisdata.ipynb`):** Filter lama (`|WAZ| <= 5.0`, `|HAZ| <= 5.0`, `|WHZ| <= 5.0` plus batas fisik yang sama) menghasilkan `39.808` baris bersih (menyaring `263` baris). Pergantian ke batas asimetris WHO 2006 menyelamatkan tepat **218 baris** kasus ekstrem valid (`40.026 - 39.808 = 218`).

### 2.3 Perhitungan Usia, Fitur Input (`X`), dan Target (`y`)
- **Perhitungan Usia (`retrain.py` baris 142–145 & `who_lms.py` baris 48–55):**
  Menggunakan **umur harian eksak dalam bulan**, bukan bulan bulat dari kolom `usia` database:
  ```python
  tgl_p = pd.to_datetime(df_raw['Tgl Pendataan'])
  tgl_l = pd.to_datetime(df_raw['Tgl Lahir'])
  df_raw['Umur_Eksak'] = (tgl_p - tgl_l).dt.days / 30.4375
  df_raw['Umur (bln)'] = df_raw['Umur_Eksak']
  ```
  *(Catatan: Pada notebook historis `basisdata.ipynb`, kolom `Umur (bln)` masih langsung memakai kolom `usia` bulat dari tabel `Pendataan`.)*
- **Fitur Input (`X`):** `['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']`
  - Encoding `JK` pada `retrain.py` baris 152–154 & 209: `le_jk.fit(['F', 'M'])` dan pemetaan eksplisit `{'M': 1, 'L': 1, 'F': 0, 'P': 0}` (di `df_clean`: `1` = 21.953 baris, `0` = 18.073 baris).
- **Target Output (`y`):** `['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']` (regresi multi-output kontinyu).

---

## 3. Pelatihan Model & Validasi

### 3.1 Metode Split Data
1. **Pipeline Aktif ([backend/retrain.py](file:///Users/rikorizky/stunting-app/backend/retrain.py)):**
   - **Proksi Identitas Anak Longitudinal:** Dibentuk dari `Tgl Lahir + '_' + JK + '_' + Posyandu` (`33.518` proksi unik pada 40.071 baris mentah; `33.481` proksi unik pada 40.026 baris bersih).
   - **5-Fold `GroupKFold(n_splits=5)`:** Membagi data berdasarkan `groups=df_raw['child_proxy'].values`. Pada setiap fold, penyaringan outlier (`clean_mask`) **hanya diterapkan pada data latih** (`trn_clean_idx`), sedangkan evaluasi dilaporkan pada dua set uji terpisah: test fold bersih (total OOF `n = 40.026`) dan test fold mentah (total OOF `n = 40.071`).
   - **Temporal Split:**
     - Data Latih (`year <= 2023`): **8.317 baris** (2021: 3.404; 2022: 1.109; 2023: 3.804).
     - Data Uji (`year == 2024`): **31.709 baris**.
   - **Kontrol Acak Setara:** `df_clean.sample(n=8317, random_state=42)` sebagai data latih dan sisa `df_clean.drop(train_rand.index)` (`31.709` baris) sebagai data uji.
   - **Pelatihan Model Final Produksi (`rf_final`):** Dilatih pada **seluruh data bersih (`n = 40.026`)**; disertai model pembanding `rf_raw_all` pada data mentah (`n = 40.071`).
2. **Notebook Historis ([backend/basisdata.ipynb](file:///Users/rikorizky/stunting-app/backend/basisdata.ipynb)):**
   - Menggunakan `train_test_split(..., test_size=0.2, random_state=42)` (rasio acak 80:20) di Cell 4 dan Cell 7 (`31.846` latih : `7.962` uji setelah filter lama `n = 39.808`), serta self-evaluation penuh di Cell 6.

### 3.2 Daftar Model & Hyperparameter Persis
#### A. Skrip Training Aktif (`backend/retrain.py`)
1. **`RandomForestRegressor` (Model Utama — `rf`, `rf_temp`, `rf_rand`, `rf_final`, `rf_raw_all`):**
   - `n_estimators=100`
   - `max_depth=20`
   - `min_samples_leaf=2`
   - `bootstrap=True`
   - `random_state=42`
   - `n_jobs=-1`
   *(Seluruh parameter lain menggunakan default `scikit-learn`: `criterion='squared_error'`, `max_features=1.0`, `min_samples_split=2`)*
2. **`LinearRegression` (`lr` — Baseline Uji-t Nadeau–Bengio di `retrain.py` baris 250):**
   - Parameter default `LinearRegression()` (fit per fold 5-fold GroupKFold pada `trn_clean_idx`).
3. **Catatan Audit atas Komparasi di `panel_a_details` & `panel_d_data` (`retrain.py` baris 469–487 & 600):**
   - Meskipun `DecisionTreeRegressor`, `Pipeline`, dan `PolynomialFeatures` diimpor pada baris 12–14 `retrain.py`, pada eksekusi skrip saat ini model `DecisionTreeRegressor` tidak di-fit ulang di `retrain.py`; metrik `Regresi Linier` (`mean_r2=0.8354`) dan `Decision Tree` (`mean_r2=0.9120`) pada `panel_a_details`, serta `hybrid_r2=[0.9885, 0.9930, 0.9785]` pada `panel_d_data`, ditulis sebagai konstanta literal, sedangkan metrik `Temporal Split (2024)`, `Multi-Output RF (Mentah)`, `Kontrol Acak (Setara)`, dan `Multi-Output RF (Bersih)` dihitung langsung secara live saat `retrain.py` dijalankan.

#### B. Model Eksplorasi Historis (`backend/basisdata.ipynb`)
1. **Cell 4 (`model_gizi`):** `RandomForestClassifier(n_estimators=100, random_state=42)` (target: `Status TB/U`).
2. **Cell 5 (`kmeans`):** `StandardScaler()` + `KMeans(n_clusters=3, random_state=42, n_init=10)` (agregasi Puskesmas).
3. **Cell 6 (`model`):** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` (target: `Status BB/U`).
4. **Cell 7 (Benchmark versi JPIT):**
   - `LinearRegression()`
   - `Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression())])`
   - `DecisionTreeRegressor(random_state=42)`
   - Single-Output `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` (3 model terpisah)
   - Multi-Output `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` (hyperparameter default tanpa `max_depth=20` / `min_samples_leaf=2`).

### 3.3 Rumus WHO 2006 LMS vs. Kalibrasi Bulanan
- **Implementasi Aktif (`backend/who_lms.py` baris 57–139):** Menggunakan **rumus resmi WHO 2006 LMS** berbasis tabel [backend/wgsData.csv](file:///Users/rikorizky/stunting-app/backend/wgsData.csv) (bukan lagi tabel kalibrasi OLS/mean-std):
  1. **Interpolasi Parameter $L, M, S$ (`get_lms_params`):**
     Menggunakan `np.interp(x_val, given_vals, ...)` pada tabel sesuai indikator (`wfa` untuk umur `0..60` bln, `hfa` untuk umur `0..60` bln, `wfh` untuk tinggi `45.0..120.0` cm) dan jenis kelamin (`1`=L, `2`=P). Di `calculate_all_who_zscores`, input lookup di-clamp ke rentang tabel (`age_clamped = min(max(age, 0.0), 60.0)`, `tb_clamped = min(max(tb, 45.0), 120.0)`).
  2. **Transformasi Box–Cox Standar (`calculate_who_zscore` baris 93–96):**
     - Jika $|L| < 10^{-7}$:
       $$Z_{\text{LMS}} = \frac{\ln(y / M)}{S}$$
     - Jika $|L| \ge 10^{-7}$:
       $$Z_{\text{LMS}} = \frac{(y / M)^L - 1}{L \cdot S}$$
  3. **Khusus HAZ (`indicator == 'hfa'`):**
     Karena nilai $L = 1.0000$ untuk seluruh baris `hfa` di `wgsData.csv`, kode langsung mengembalikan `float(z_lms)` **tanpa koreksi ekor** (baris 99–100).
  4. **Ekstensi Linier *Restricted-Tail* untuk WAZ (`wfa`) dan WHZ (`wfh`) saat $|Z_{\text{LMS}}| > 3.0$ (baris 103–114):**
     - Jika $Z_{\text{LMS}} > 3.0$:
       $$SD3_{+} = M \cdot (1 + 3 L S)^{1/L}, \quad SD2_{+} = M \cdot (1 + 2 L S)^{1/L}$$
       $$Z^* = 3.0 + \frac{y - SD3_{+}}{SD3_{+} - SD2_{+}}$$
       *(atau $M \cdot e^{3S}$ dan $M \cdot e^{2S}$ bila $|L| < 10^{-7}$)*
     - Jika $Z_{\text{LMS}} < -3.0$:
       $$SD3_{-} = M \cdot (1 - 3 L S)^{1/L}, \quad SD2_{-} = M \cdot (1 - 2 L S)^{1/L}$$
       $$Z^* = -3.0 + \frac{y - SD3_{-}}{SD2_{-} - SD3_{-}}$$
       *(Catatan: Di kode ditulis `diff_neg = sd2_neg - sd3_neg` > 0 dan `z_star = -3.0 + ((y - sd3_neg) / diff_neg)`, yang secara aljabar identik dengan $-3 - \frac{SD3_{-} - y}{SD2_{-} - SD3_{-}}$).*
- **Implementasi Historis (`backend/basisdata.ipynb` Cell 7 baris 447–475, tidak lagi dipakai API):** Sebelumnya memakai `get_who_table(train_data)` yang melakukan regresi OLS bulanan `LinearRegression().fit(s[['Z-score BB/U']], s['Berat (kg)'])` untuk memperoleh intercept ($M$) dan slope ($SD$) per usia 0–60 bulan, disertai penambalan nilai tetap di usia tertentu dan rumus linear $(y - \text{mean}) / \text{sd}$.

---

## 4. Arsitektur Backend Flask API & Triase

### 4.1 Daftar Endpoint & Skema JSON (`backend/main.py`)

| Endpoint | Metode | Input yang Diterima | Output JSON & Kode Status |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Tidak ada | **200:** `{ status: "healthy", service, who_lms: { available, records, path }, rf_model: { available, path, status: "ready" \| "offline_fallback_to_who" }, database: { connected, target_table: "ml" } }` |
| `/predict` | `POST` | JSON: `jk` / `jenis_kelamin` / `gender` (17 varian diterima: `l`, `laki-laki`, `laki - laki`, `lakilaki`, `laki`, `male`, `m`, `1`, `pria`, `cowok`, `p`, `perempuan`, `female`, `f`, `2`, `wanita`, `cewek`); (`tgl_lahir`/`birth_date` & `tgl_pendataan`/`measurement_date`) **atau** `umur`/`umur_bulan`/`usia`; `bb`/`berat_badan`/`berat`; `tb`/`tinggi_badan`/`tinggi`. | **200:** `{ jk, umur, bb, tb, exact_age_used, engine_used, takeover_reason, is_anomaly, triage_level, triage_name, triage_flag, violations, raw_z_bbu, raw_z_tbu, raw_z_bbtb, z_bbu, z_tbu, z_bbtb, z_who: {waz, haz, whz}, z_rf: {waz, haz, whz} \| null, rf_discrepancy: {waz, haz, whz, max} \| null, status_bbu, status_tbu, status_bbtb, saran, chart_image }` <br> **400/500:** `{ error }` |
| `/save` | `POST` | JSON wajib: `jk`, `umur`, `bb`, `tb`, `z_bbu`, `z_tbu`, `z_bbtb`, `status_bbu`, `status_tbu`, `status_bbtb`, `saran`. | **201:** `{ message, id }` <br> **400:** field hilang/tidak valid <br> **503:** MySQL gagal konek <br> **500:** error SQL |
| `/evaluation` | `GET` | Query opsional: `?mode=force_fallback` (default `'auto'`). | **200:** Seluruh isi `evaluation_metrics.json` + `evaluation_mode: "live_test_set"` + `chart_image` (PNG 4-panel base64); atau objek `fallback_data` dengan `evaluation_mode: "static_fallback"`. |

### 4.2 Logika Inferensi Persis di `/predict`
Berdasarkan [backend/main.py](file:///Users/rikorizky/stunting-app/backend/main.py#L268-L355):
1. **Validasi Dasar:** Mengembalikan HTTP 400 jika `jk` tidak dikenali, tanggal tidak valid/parameter wajib kosong, atau `umur < 0 or bb <= 0 or tb <= 0`.
2. **Mesin Utama (WHO 2006 LMS):** Menghitung `raw_z_who_waz`, `raw_z_who_haz`, `raw_z_who_whz` melalui `calculate_all_who_zscores(jk_standard, umur, bb, tb)` untuk **ketiga indikator** (WAZ, HAZ, dan WHZ).
3. **Pemeriksaan Tambahan (Multi-Output RF):** Jika `model is not None`, menjalankan `model.predict(DataFrame([[jk_enc, umur, bb, tb]], columns=['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']))` untuk memperoleh pembanding `rf_pred_waz`, `rf_pred_haz`, `rf_pred_whz`, serta menghitung `rf_discrepancy = |Z_WHO - Z_RF|` per indikator dan nilai maksimumnya (`max_disc`).
4. **Penentuan `engine_used` & `takeover_reason` (Tail Safety Guard):**
   - Jika `model is None`: `engine_used = "WHO_2006_LMS_Mandiri"`.
   - Jika `raw_z_who_whz < -2.0 or rf_pred_whz < -2.0`: `engine_used = "WHO_2006_LMS_Tail_Safety_Guard"`.
   - Else jika `max_disc > 1.0`: `engine_used = "WHO_2006_LMS_Takeover_High_Discrepancy"`.
   - Else: `engine_used = "Hibrida_WHO_LMS_dengan_Validasi_RF"`.
5. **Keluaran Aktif Utama (baris 326–328):**
   ```python
   active_raw_waz = raw_z_who_waz
   active_raw_haz = raw_z_who_haz
   active_raw_whz = raw_z_who_whz
   ```
   Dengan demikian, **seluruh 3 indikator diagnosis (`raw_z_bbu`, `raw_z_tbu`, `raw_z_bbtb` dan statusnya) selalu bersumber dari mesin WHO 2006 LMS**, sementara keluaran Multi-Output RF disajikan di field `z_rf` dan `rf_discrepancy` sebagai pemeriksaan silang.

### 4.3 Aturan Pengecekan Anomali & Triase 6 Tingkat
1. **Urutan Eksekusi (Pre-Clamping Anomaly Gate):**
   - Pengecekan anomali (`check_who_plausibility`) dan klasifikasi triase (`evaluate_six_level_triage`) dieksekusi **SEBELUM clamping** pada nilai mentah `active_raw_waz`, `active_raw_haz`, `active_raw_whz` (`main.py` baris 331–337).
   - **Clamping Terkendali** (`np.clip(..., -5.0, 5.0)`) baru diterapkan pada baris 350–352 (`z_bbu`, `z_tbu`, `z_bbtb`) untuk tampilan dan pembuatan grafik `generate_chart`.
2. **Syarat Anomali (`check_who_plausibility`, `who_lms.py` baris 141–170):**
   Memicu `is_anomaly = True` bila **salah satu** terpenuhi:
   - `bb < 1.5` atau `bb > 35.0` kg
   - `tb < 38.0` atau `tb > 130.0` cm
   - `age_months <= 6.0` dan `bb > 15.0` kg
   - `waz < -6.0` atau `waz > 5.0`
   - `haz < -6.0` atau `haz > 6.0`
   - `whz < -5.0` atau `whz > 5.0`
3. **Klasifikasi Status Individual PMK No. 2/2020 (dibulatkan 2 desimal `z_val = round(float(z), 2)`):**
   - **Jika `is_anomaly == True`:** ketiga status menjadi `"Perlu Verifikasi Data"`.
   - **BB/U (`classify_status_bbu`):** `< -3.0` (`Berat Badan Sangat Kurang`), `[-3.0, -2.0)` (`Berat Badan Kurang`), `[-2.0, 1.0]` (`Berat Badan Normal`), `> 1.0` (`Risiko Berat Badan Lebih`).
   - **TB/U (`classify_status_tbu`):** `< -3.0` (`Sangat Pendek`), `[-3.0, -2.0)` (`Pendek`), `[-2.0, 3.0]` (`Normal`), `> 3.0` (`Tinggi`).
   - **BB/TB (`classify_status_bbtb`):** `< -3.0` (`Gizi Buruk`), `[-3.0, -2.0)` (`Gizi Kurang`), `[-2.0, 1.0]` (`Gizi Baik (Normal)`), `(1.0, 2.0]` (`Berisiko Gizi Lebih`), `(2.0, 3.0]` (`Gizi Lebih`), `> 3.0` (`Obesitas`).
4. **Hierarki Triase Enam Tingkat Berurutan (`evaluate_six_level_triage`, `who_lms.py` baris 232–355):**
   Menggunakan nilai `z_w = round(waz, 2)`, `z_h = round(haz, 2)`, `z_wh = round(whz, 2)` secara berurutan (if-elif berjenjang):
   1. **Tingkat 1 – Verifikasi Pengukuran Ulang (`VERIFIKASI_PENGUKURAN_ULANG`):** `is_anomaly == True`. Jika `z_wh < -3.0 or z_w < -3.0`, menyertakan `"PERINGATAN SEGERA: Data terindikasi mengalami severe wasting (WHZ < -3.0 SD). Jika hasil pengukuran ulang mengonfirmasi nilai ini, anak wajib dirujuk segera ke Puskesmas/Rumah Sakit untuk penanganan gizi buruk darurat (F-75/F-100)!"`.
   2. **Tingkat 2 – Gizi Buruk Akut (Kritis) (`GIZI_BURUK_AKUT`):** `z_wh < -3.0`. Rujuk segera ke Puskesmas/RS, tata laksana gizi buruk F-75 (stabilisasi), F-100, dan mikronutrien lengkap.
   3. **Tingkat 3 – Stunting Berat Proporsional (`STUNTING_BERAT_PROPORSIONAL`):** `z_h < -3.0 and z_wh >= -2.0`. Evaluasi medis berkala, protein hewani harian, PMT berbasis pangan lokal, konseling PMBA (**eksplisit: BUKAN formula F-75/F-100**).
   4. **Tingkat 4 – Gizi Kurang atau Pendek (`GIZI_KURANG_ATAU_PENDEK`):** `(-3.0 <= z_h < -2.0) or (-3.0 <= z_wh < -2.0) or (z_w < -2.0)`. Protein hewani harian, makanan padat gizi, pemantauan Posyandu, konseling PMBA.
   5. **Tingkat 5 – Risiko Gizi Lebih atau Obesitas (`RISIKO_GIZI_LEBIH_OBESITAS`):** `z_wh > 1.0 or z_w > 1.0`. Batasi makanan manis tinggi gula/lemak jenuh, tingkatkan aktivitas fisik, konsultasi nutrisionis.
   6. **Tingkat 6 – Kondisi Optimal (Normal) (`OPTIMAL_NORMAL`):** Kondisi fallback terakhir saat seluruh indeks dalam rentang normal.

### 4.4 Penggunaan Tabel MySQL Saat API Berjalan
Saat server Flask [backend/main.py](file:///Users/rikorizky/stunting-app/backend/main.py) berjalan:
- Hanya mengakses database MySQL `kaggle` pada `/health` (cek koneksi saja) dan `/save`:
  - `CREATE TABLE IF NOT EXISTS ml (...)` (dengan kolom: `id`, `created_at`, `jk`, `umur_bln`, `berat_kg`, `tinggi_cm`, `prediksi_zscore_bbu`, `prediksi_zscore_tbu`, `prediksi_zscore_bbtb`, `status_bbu_ai`, `status_tbu_ai`, `status_bbtb_ai`, `saran_tindakan`).
  - `INSERT INTO ml (...) VALUES (...)` (dengan nilai Z-score dijepit ke `[-99.99, 99.99]` agar sesuai `DECIMAL(5,2)`).
- Kelima tabel historis (`Pendataan`, `Anak`, `Wilayah`, `Puskesmas`, `Posyandu`) **tidak pernah dibaca maupun dimodifikasi** selama API berjalan.

---

## 5. Hasil Evaluasi Aktual

### 5.1 Metrik yang Tercatat pada Artefak [backend/evaluation_metrics.json](file:///Users/rikorizky/stunting-app/backend/evaluation_metrics.json)
Seluruh metrik berikut diverifikasi langsung dari `evaluation_metrics.json` dan hasil `GET /evaluation` (`evaluation_mode = "live_test_set"`):

#### A. Validasi 5-Fold `GroupKFold` (Proksi Anak)
| Skenario Uji | $n$ | Mean $R^2$ | $R^2$ BB/U | $R^2$ TB/U | $R^2$ BB/TB | RMSE | MAE | MedAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test Fold Bersih (RF)** | 40.026 | **0.9695** | 0.9694 | 0.9675 | 0.9717 | **0.1830** | **0.1051** | **0.0608** |
| **Test Fold Mentah (RF)** | 40.071 | **0.6504** | 0.9397 | 0.9663 | 0.0451 | **2.8897** | **0.1154** | **0.0609** |

#### B. Temporal Split (2021–2023 vs. 2024) & Kontrol Acak
| Skenario Uji | $n$ Latih | $n$ Uji | Mean $R^2$ | $R^2$ BB/U | $R^2$ TB/U | $R^2$ BB/TB | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Temporal Split (Uji 2024)** | 8.317 | 31.709 | **0.3415** | 0.5022 | -0.2506 | 0.7730 | **0.8590** | **0.5471** |
| **Kontrol Acak Setara** | 8.317 | 31.709 | **0.9465** | 0.9500 | 0.9433 | 0.9463 | **0.2427** | **0.1454** |

#### C. Uji-t Berpasangan Terkoreksi Nadeau–Bengio (RF vs. Linear Regression)
- `mean_diff_rmse`: `0.2944`
- `correction_factor_C`: `0.45` ($1/5 + n_{\text{test}}/n_{\text{train}}$)
- `t_statistic`: `125.1745` (`degrees_of_freedom = 4`)
- `p_value`: `2.4428865896083695e-08` (`is_significant = true`)

#### D. Metrik Klinis Out-of-Fold (PMK No. 2/2020)
- **Severe Wasting (`WHZ < -3.0 SD`, `n_cases = 346`):**
  - **RF Murni:** `rf_sensitivity = 0.4682` (46,82%), `rf_specificity = 0.9994` (99,94%), `rf_precision = 0.8710` (87,10%), `rf_f1 = 0.6090`
  - **Hybrid SafeGuard (WHO LMS Takeover):** `hybrid_safeguard_sensitivity = 1.0` (100,0% — nilai tercatat di `evaluation_metrics.json` & `retrain.py` baris 686), `hybrid_safeguard_specificity = 0.9995` (nilai tercatat di `retrain.py` baris 687)
- **Stunting (`HAZ < -2.0 SD`, `n_cases = 16.174`):**
  - `sensitivity = 0.9494` (94,94%), `specificity = 0.9632` (96,32%)

#### E. Feature Importance (MDI Bersih vs. Mentah & Permutation Importance)
| Fitur | MDI Bersih (`n = 40.026`) | MDI Mentah (`n = 40.071`) | Permutation Importance (`mean ± std`) |
| :--- | :---: | :---: | :---: |
| **Umur (bln)** | `0.3439` (34.4%) | `0.2820` (28.2%) | `4.3645 ± 0.0650` |
| **Tinggi (cm)** | `0.3196` (32.0%) | `0.4220` (42.2%) | `4.0120 ± 0.0618` |
| **Berat (kg)** | `0.3121` (31.2%) | `0.2845` (28.4%) | `4.2740 ± 0.0667` |
| **Jenis Kelamin** | `0.0245` (2.5%) | `0.0116` (1.2%) | `0.0597 ± 0.0009` |

#### F. Stratifikasi Penyaringan Anomali (`outlier_distribution` / `panel_c`)
- **Data Normal (`|Z| <= 3.0`):** `34.649` baris (`86.5%`)
- **Kasus Ekstrem Valid (`3.0 < |Z|`):** `5.377` baris (`13.4%`)
- **Anomali Tersaring (WHO/Fisik):** `45` baris (`0.11%`)
- **Total:** `40.071` baris

#### G. Catatan Metrik Notebook Historis (`backend/basisdata.ipynb`, untuk jejak audit)
- Cell 4 (`RandomForestClassifier` Status TB/U, `n_test = 8.015`): Akurasi `96.07%`.
- Cell 6 (`RandomForestClassifier` Status BB/U self-evaluation `n = 40.071`): Akurasi `99.59%`.
- Cell 11/12 (Evaluasi awal sebelum refaktorisasi): `BB/U R² = 0.9866`, `TB/U R² = 0.9928`, `BB/TB R² = 0.8621` (RMSE `1.8980`).

---

### 5.2 Konstanta Fallback Persis di `GET /evaluation`
Di [backend/main.py](file:///Users/rikorizky/stunting-app/backend/main.py#L595-L651), jika `evaluation_metrics.json` tidak ada atau parameter `?mode=force_fallback` dikirim, endpoint mengembalikan objek `fallback_data` berikut secara persis:

```json
{
  "evaluation_mode": "static_fallback",
  "metrics": {
    "mean_r2": 0.9695,
    "rmse": 0.183,
    "mae": 0.1051,
    "medae": 0.0608
  },
  "targets_info": [
    {"name": "BB/U (WAZ)", "key": "Z-score BB/U", "r2": 0.9694, "color": "#4a90e2"},
    {"name": "TB/U (HAZ)", "key": "Z-score TB/U", "r2": 0.9675, "color": "#38b2ac"},
    {"name": "BB/TB (WHZ)", "key": "Z-score BB/TB", "r2": 0.9717, "color": "#ed8936"}
  ],
  "scatter": {
    "BB/U (WAZ)": {"actual": [0.1, -1.2, 0.5], "predicted": [0.12, -1.18, 0.49]},
    "TB/U (HAZ)": {"actual": [-0.5, -2.1, 1.0], "predicted": [-0.48, -2.07, 0.98]},
    "BB/TB (WHZ)": {"actual": [0.2, 0.8, -1.5], "predicted": [0.19, 0.82, -1.48]}
  },
  "feature_importance": {
    "features": ["Umur (bln)", "Tinggi (cm)", "Berat (kg)", "Jenis Kelamin"],
    "importances": [0.3439, 0.3196, 0.3121, 0.0245],
    "colors": ["#718096", "#1d70b8", "#102a43", "#0e7490"]
  },
  "outlier_distribution": {
    "total": 40071,
    "clean": 40026,
    "filtered": 45,
    "categories": ["Data Normal (|Z| ≤ 3,0)", "Kasus Ekstrem Valid (3,0 < |Z|)", "Anomali Tersaring (WHO/Fisik)"],
    "counts": [34650, 5376, 45],
    "percentages": ["86.5%", "13.4%", "0.11%"]
  },
  "group_kfold": {
    "n_splits": 5,
    "clean_mean_r2": 0.9695,
    "clean_rmse": 0.183,
    "clean_mae": 0.1051
  },
  "nadeau_bengio_test": {
    "baseline_model": "Linear Regression",
    "mean_diff_rmse": 0.2944,
    "correction_factor_C": 0.45,
    "t_statistic": 125.1745,
    "degrees_of_freedom": 4,
    "p_value": 2.44e-08,
    "is_significant": true
  },
  "clinical_metrics_oof": {
    "severe_wasting": {
      "target": "WHZ < -3.0 SD",
      "n_cases": 346,
      "rf_sensitivity": 0.4682,
      "rf_specificity": 0.9994,
      "hybrid_safeguard_sensitivity": 1.0
    }
  }
}
```
*(Catatan audit kecil: pada konstanta `fallback_data['outlier_distribution']['counts']`, tertulis `[34650, 5376, 45]`, sedangkan pada `evaluation_metrics.json` live hasil hitungan aktual `retrain.py` adalah `[34649, 5377, 45]`.)*

---

### 5.3 Hasil Eksekusi Langsung `POST /predict` untuk 3 Kasus Uji & Unit Test
Pengujian dijalankan langsung menggunakan `app.test_client()` terhadap [backend/main.py](file:///Users/rikorizky/stunting-app/backend/main.py) dan `python3 -m unittest -v tests/test_screening_system.py` (**8 dari 8 test `OK`**):

#### (a) Kasus Normal (`jk: "L"`, `umur: 24`, `bb: 12.2`, `tb: 87.8`)
- **HTTP Status:** `200`
- **WHO LMS (`z_who`):** `waz = 0.0349`, `haz = 0.2239`, `whz = -0.1621`
- **Pembanding RF (`z_rf`):** `waz = 0.1599`, `haz = 0.3474`, `whz = -0.0828`
- **`rf_discrepancy`:** `waz = 0.125`, `haz = 0.1235`, `whz = 0.0793`, `max = 0.125`
- **Engine:** `Hibrida_WHO_LMS_dengan_Validasi_RF` (*Prediksi RF Sesuai Standar WHO LMS (|selisih| <= 1.0 SD)*)
- **Z-Score Output (`z_bbu`, `z_tbu`, `z_bbtb`):** `0.0349`, `0.2239`, `-0.1621`
- **Status Individual:** `Berat Badan Normal` | `Normal` | `Gizi Baik (Normal)`
- **Triase:** `triage_level = 6` (`Tingkat 6 – Kondisi Optimal (Normal)`), `is_anomaly = false`

#### (b) Kasus Ekstrem Log 582 (`jk: "P"`, `umur: 22`, `bb: 7.0`, `tb: 90.0`)
- **HTTP Status:** `200`
- **WHO LMS (`z_who` / `raw_z_*`):** `waz = -3.8321`, `haz = 1.7294`, **`whz = -6.3428`**
- **Pembanding RF (`z_rf`):** `waz = -2.7874`, `haz = -0.5965`, **`whz = -3.5275`**
- **`rf_discrepancy`:** `waz = 1.0447`, `haz = 2.3259`, `whz = 2.8153`, `max = 2.8153`
- **Engine:** `WHO_2006_LMS_Tail_Safety_Guard` (*Proteksi Ekor Wasting Kritis (WHZ < -2.0 SD) - WHO LMS Mengambil Alih*)
- **Z-Score Clamped Output (`z_bbu`, `z_tbu`, `z_bbtb`):** `-3.8321`, `1.7294`, `-5.0`
- **Status Individual:** `Perlu Verifikasi Data` (ketiga indeks)
- **Triase:** `triage_level = 1` (`Tingkat 1 – Verifikasi Pengukuran Ulang`), `is_anomaly = true`
- **Violations:** `["Z-score BB/TB (-6.34) melanggar batas plausibilitas WHO [-5.0, +5.0]"]`
- **Saran Klinis:** Menyertakan peringatan darurat bahwa data terindikasi mengalami *severe wasting* (`WHZ < -3.0 SD`) dan wajib dirujuk segera ke Puskesmas/RS untuk penanganan F-75/F-100 apabila terkonfirmasi saat pengukuran ulang.

#### (c) Kasus Anomali Fisik Baris 40035 (`jk: "L"`, `umur: 0`, `bb: 28.0`, `tb: 48.0`)
- **HTTP Status:** `200`
- **WHO LMS (`z_who` / `raw_z_*`):** `waz = 40.5755`, `haz = -0.9953`, `whz = 68.9874`
- **Pembanding RF (`z_rf`):** `waz = 1.8368`, `haz = -2.3928`, `whz = 4.0542`
- **`rf_discrepancy`:** `waz = 38.7387`, `haz = 1.3975`, `whz = 64.9332`, `max = 64.9332`
- **Engine:** `WHO_2006_LMS_Takeover_High_Discrepancy` (*Perbedaan Model Signifikan (64.93 SD > 1.0 SD) - WHO LMS Mengambil Alih*)
- **Z-Score Clamped Output (`z_bbu`, `z_tbu`, `z_bbtb`):** `5.0`, `-0.9953`, `5.0`
- **Status Individual:** `Perlu Verifikasi Data` (ketiga indeks)
- **Triase:** `triage_level = 1` (`Tingkat 1 – Verifikasi Pengukuran Ulang`), `is_anomaly = true`
- **Violations:**
  1. `"Bayi usia <= 6 bulan (0.0 bln) dengan BB > 15 kg (28.0 kg) tidak plausibel"`
  2. `"Z-score BB/U (+40.58) melanggar batas plausibilitas WHO [-6.0, +5.0]"`
  3. `"Z-score BB/TB (+68.99) melanggar batas plausibilitas WHO [-5.0, +5.0]"`
