from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import mysql.connector
from mysql.connector import Error
import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import json
import logging

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app)

# ========== KONFIGURASI DATABASE ==========
DB_CONFIG = {
    'host': 'localhost',
    'database': 'kaggle',
    'user': 'root',
    'password': ''
}

def get_db_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        logging.error(f"DB connection error: {e}")
        return None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== LOAD MODEL DAN ARTEFAK BERSIH ==========
fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

try:
    model_path = os.path.join(BASE_DIR, 'model_rf_multi.pkl')
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, 'model_multi.pkl')
    model = joblib.load(model_path)
    le = joblib.load(os.path.join(BASE_DIR, 'le_jk_multi.pkl'))
    fitur_kolom = joblib.load(os.path.join(BASE_DIR, 'fitur_kolom.pkl'))
    target_kolom = joblib.load(os.path.join(BASE_DIR, 'target_kolom.pkl'))
    df_ml = joblib.load(os.path.join(BASE_DIR, 'df_ml_multi.pkl'))
    y_pred = joblib.load(os.path.join(BASE_DIR, 'y_pred_multi.pkl'))
    logging.info("Model dan artefak bersih berhasil dimuat")
    logging.info(f"le.classes_ = {le.classes_}")
except Exception as e:
    logging.error(f"Gagal load model: {e}")
    model = None
    le = None
    df_ml = None
    y_pred = None

# ========== TABEL REFERENSI WHO 2006 / PERMENKES NO. 2 TAHUN 2020 (61 TITIK USIA) ==========
def build_who_data():
    """
    Data WHO Child Growth Standards 2006 / Permenkes RI Nomor 2 Tahun 2020
    untuk 61 titik usia (0-60 bulan setiap bulan) per jenis kelamin (L dan P).
    Secara biologis rata-rata berat dan tinggi badan laki-laki lebih besar daripada perempuan.
    """
    ages = np.arange(61)

    # ---- Laki-laki (L / Male) ----
    mean_bb_L = np.array([
        3.78, 5.13, 6.01, 6.73, 7.19, 7.67, 8.10, 8.43, 8.74, 8.99,
        9.27, 9.56, 9.71, 9.94, 10.11, 10.33, 10.53, 10.73, 10.94, 11.14,
        11.39, 11.58, 11.77, 11.99, 12.17, 12.35, 12.56, 12.66, 12.96, 13.11,
        13.26, 13.44, 13.57, 13.74, 13.96, 14.10, 14.29, 14.43, 14.57, 14.83,
        14.89, 15.07, 15.21, 15.33, 15.58, 15.77, 15.91, 16.09, 16.25, 16.40,
        16.58, 16.66, 16.78, 17.01, 17.24, 17.37, 17.49, 17.66, 17.92, 18.05,
        18.22
    ])
    sd_bb_L = np.array([
        0.37, 0.62, 0.65, 0.73, 0.72, 0.74, 0.83, 0.85, 0.86, 0.88,
        0.90, 0.97, 0.94, 0.97, 0.96, 1.00, 1.01, 1.05, 1.06, 1.08,
        1.12, 1.15, 1.17, 1.19, 1.21, 1.23, 1.26, 1.23, 1.34, 1.33,
        1.33, 1.35, 1.35, 1.38, 1.43, 1.43, 1.45, 1.48, 1.48, 1.56,
        1.53, 1.56, 1.56, 1.56, 1.64, 1.68, 1.67, 1.72, 1.73, 1.76,
        1.79, 1.76, 1.76, 1.82, 1.89, 1.89, 1.89, 1.93, 2.00, 2.21,
        2.07
    ])
    mean_tb_L = np.array([
        51.93, 56.90, 60.20, 62.86, 64.79, 66.66, 68.27, 69.85, 71.17, 72.56,
        73.86, 75.08, 76.29, 77.42, 78.55, 79.61, 80.59, 81.63, 82.55, 83.21,
        84.56, 85.39, 86.27, 87.13, 87.72, 88.58, 89.35, 90.07, 90.90, 91.70,
        92.35, 93.07, 93.92, 94.49, 95.23, 95.91, 96.50, 97.12, 97.81, 98.37,
        98.96, 99.57, 100.20, 100.44, 101.37, 102.04, 102.50, 103.19, 103.71, 104.27,
        104.86, 105.35, 105.90, 106.45, 107.09, 107.57, 108.16, 108.64, 109.20, 109.76,
        110.12
    ])
    sd_tb_L = np.array([
        1.60, 2.04, 2.11, 2.22, 2.15, 2.13, 2.20, 2.27, 2.21, 2.29,
        2.30, 2.39, 2.41, 2.48, 2.55, 2.61, 2.63, 2.77, 2.74, 2.66,
        2.88, 2.92, 2.99, 3.03, 3.05, 3.18, 3.20, 3.24, 3.36, 3.42,
        3.42, 3.47, 3.57, 3.60, 3.67, 3.72, 3.72, 3.78, 3.84, 3.86,
        3.90, 3.94, 3.99, 3.85, 4.07, 4.12, 4.11, 4.22, 4.22, 4.27,
        4.32, 4.32, 4.37, 4.40, 4.49, 4.51, 4.53, 4.53, 4.57, 4.62,
        4.64
    ])

    # ---- Perempuan (P / Female) ----
    mean_bb_P = np.array([
        3.51, 4.76, 5.49, 6.12, 6.61, 7.11, 7.50, 7.81, 8.09, 8.37,
        8.63, 8.84, 9.12, 9.31, 9.50, 9.72, 9.92, 10.11, 10.33, 10.58,
        10.74, 10.88, 11.16, 11.36, 11.58, 11.78, 11.96, 12.16, 12.35, 12.57,
        12.70, 12.91, 13.12, 13.34, 13.44, 13.59, 13.83, 14.01, 14.10, 14.32,
        14.51, 14.75, 14.87, 15.03, 15.22, 15.33, 15.48, 15.79, 15.91, 16.05,
        16.19, 16.36, 16.54, 16.74, 16.96, 17.10, 17.36, 17.47, 17.48, 17.60,
        17.71
    ])
    sd_bb_P = np.array([
        0.34, 0.54, 0.60, 0.65, 0.70, 0.76, 0.81, 0.84, 0.84, 0.89,
        0.91, 0.92, 0.98, 0.97, 0.95, 1.00, 1.04, 1.06, 1.05, 1.12,
        1.12, 1.08, 1.13, 1.17, 1.21, 1.22, 1.23, 1.24, 1.27, 1.31,
        1.28, 1.33, 1.36, 1.40, 1.38, 1.39, 1.44, 1.46, 1.44, 1.48,
        1.52, 1.59, 1.58, 1.59, 1.63, 1.62, 1.63, 1.74, 1.73, 1.74,
        1.75, 1.89, 1.80, 1.84, 1.90, 1.89, 2.00, 1.99, 1.91, 2.10,
        1.94
    ])
    mean_tb_P = np.array([
        50.40, 55.77, 58.47, 60.82, 62.86, 64.82, 66.53, 68.00, 69.44, 70.82,
        72.19, 73.43, 74.65, 75.76, 76.86, 77.99, 79.00, 80.12, 80.92, 82.00,
        82.89, 83.93, 84.85, 85.76, 86.27, 87.05, 87.93, 88.83, 89.48, 90.40,
        91.07, 91.80, 92.57, 93.28, 94.09, 94.66, 95.47, 96.15, 96.86, 97.50,
        98.16, 98.71, 99.46, 99.96, 100.70, 101.25, 101.87, 102.47, 103.06, 103.68,
        104.18, 104.78, 105.33, 106.03, 106.45, 107.02, 107.64, 108.11, 108.59, 109.20,
        109.58
    ])
    sd_tb_P = np.array([
        1.17, 1.98, 2.00, 1.97, 2.09, 2.15, 2.26, 2.32, 2.31, 2.41,
        2.44, 2.52, 2.51, 2.52, 2.56, 2.66, 2.74, 2.86, 2.73, 2.83,
        2.90, 3.01, 3.08, 3.10, 3.16, 3.14, 3.25, 3.27, 3.33, 3.43,
        3.45, 3.47, 3.56, 3.60, 3.68, 3.65, 3.78, 3.82, 3.87, 3.89,
        3.96, 3.99, 4.06, 4.03, 4.14, 4.14, 4.19, 4.25, 4.27, 4.31,
        4.34, 4.38, 4.43, 4.49, 4.46, 4.55, 4.59, 4.61, 4.62, 4.70,
        4.79
    ])

    return {
        'L': {'ages': ages, 'mean_bb': mean_bb_L, 'sd_bb': sd_bb_L, 'mean_tb': mean_tb_L, 'sd_tb': sd_tb_L},
        'P': {'ages': ages, 'mean_bb': mean_bb_P, 'sd_bb': sd_bb_P, 'mean_tb': mean_tb_P, 'sd_tb': sd_tb_P}
    }

WHO_DATA = build_who_data()

def get_who_params(jenis_kelamin, umur):
    """
    Mengambil parameter referensi WHO bulanan (mean & SD untuk BB dan TB).
    Jika umur berupa pecahan bulan (misal 24.5 bulan), dilakukan interpolasi linier.
    """
    data = WHO_DATA[jenis_kelamin]
    ages = data['ages']
    mean_bb = float(np.interp(umur, ages, data['mean_bb']))
    sd_bb   = float(np.interp(umur, ages, data['sd_bb']))
    mean_tb = float(np.interp(umur, ages, data['mean_tb']))
    sd_tb   = float(np.interp(umur, ages, data['sd_tb']))
    return mean_bb, sd_bb, mean_tb, sd_tb

# ========== FUNGSI KLASIFIKASI STATUS GIZI (PMK NO. 2 TAHUN 2020) ==========
def cek_status_bbu(z):
    """
    Klasifikasi Indeks Berat Badan menurut Umur (BB/U) sesuai PMK No. 2 Tahun 2020:
    - z < -3.0          : Berat Badan Sangat Kurang
    - -3.0 <= z < -2.0  : Berat Badan Kurang
    - -2.0 <= z <= 1.0  : Berat Badan Normal
    - z > 1.0           : Risiko Berat Badan Lebih
    (Kategori Obesitas tidak ada pada BB/U; hanya dikonfirmasi via BB/TB).
    """
    z_val = round(float(z), 2)
    if z_val < -3.0:
        return "Berat Badan Sangat Kurang"
    elif -3.0 <= z_val < -2.0:
        return "Berat Badan Kurang"
    elif -2.0 <= z_val <= 1.0:
        return "Berat Badan Normal"
    else:
        return "Risiko Berat Badan Lebih"

def cek_status_tbu(z):
    """
    Klasifikasi Indeks Panjang/Tinggi Badan menurut Umur (PB/U atau TB/U) sesuai PMK No. 2 Tahun 2020:
    - z < -3.0          : Sangat Pendek
    - -3.0 <= z < -2.0  : Pendek
    - -2.0 <= z <= 3.0  : Normal
    - z > 3.0           : Tinggi
    """
    z_val = round(float(z), 2)
    if z_val < -3.0:
        return "Sangat Pendek"
    elif -3.0 <= z_val < -2.0:
        return "Pendek"
    elif -2.0 <= z_val <= 3.0:
        return "Normal"
    else:
        return "Tinggi"

def cek_status_bbtb(z):
    """
    Klasifikasi Indeks Berat Badan menurut Panjang/Tinggi Badan (BB/PB atau BB/TB) sesuai PMK No. 2 Tahun 2020:
    - z < -3.0          : Gizi Buruk
    - -3.0 <= z < -2.0  : Gizi Kurang
    - -2.0 <= z <= 1.0  : Gizi Baik (Normal)
    - 1.0 < z <= 2.0    : Berisiko Gizi Lebih
    - 2.0 < z <= 3.0    : Gizi Lebih
    - z > 3.0           : Obesitas
    """
    z_val = round(float(z), 2)
    if z_val < -3.0:
        return "Gizi Buruk"
    elif -3.0 <= z_val < -2.0:
        return "Gizi Kurang"
    elif -2.0 <= z_val <= 1.0:
        return "Gizi Baik (Normal)"
    elif 1.0 < z_val <= 2.0:
        return "Berisiko Gizi Lebih"
    elif 2.0 < z_val <= 3.0:
        return "Gizi Lebih"
    else:
        return "Obesitas"

# ========== FUNGSI REKOMENDASI KLINIS (PMK NO. 2 TAHUN 2020) ==========
def dapatkan_saran_tindakan(status_bbu, status_tbu, status_bbtb, z_bbu=0, z_tbu=0, z_bbtb=0, is_anomaly=False):
    # 1. Anomali Pra-Pembatasan: input di luar kelayakan fisik atau biologis
    if is_anomaly:
        return ("⚠️ VERIFIKASI PENGUKURAN ULANG: Nilai pengukuran berada di luar batas fisik atau rentang biologis normal balita. "
                "Lakukan pengukuran ulang berat badan dan tinggi badan secara teliti sebelum menentukan diagnosis atau tindakan medis.")

    # 2. Protokol Gizi Buruk Akut (z_bbtb < -3.0 atau status Gizi Buruk)
    if status_bbtb == "Gizi Buruk" or z_bbtb < -3.0:
        return ("⚠️ INTERVENSI KRITIS (GIZI BURUK AKUT): Rujuk anak segera ke Rumah Sakit/Puskesmas untuk tata laksana gizi buruk. "
                "Berikan Formula 75/Formula 100 atas pengawasan medis, serta suplemen mikronutrien lengkap.")

    # 3. Protokol Sangat Pendek proporsional (z_tbu < -3.0 namun z_bbtb >= -2.0)
    if (status_tbu == "Sangat Pendek" or z_tbu < -3.0) and (z_bbtb >= -2.0):
        return ("⚠️ INTERVENSI STUNTING INTENSIF: Anak terindikasi mengalami stunting berat (sangat pendek). "
                "Prioritaskan evaluasi medis berkala, asupan Protein Hewani konsentrasi tinggi (telur, ikan, daging ayam), "
                "dan Pemberian Makanan Tambahan (PMT) berbasis pangan lokal (bukan formula F-75/F-100). Lakukan konseling PMBA di Puskesmas/Posyandu.")

    # 4. Protokol Stunting / Pendek / Gizi Kurang lainnya
    if status_tbu == "Pendek" or status_bbtb == "Gizi Kurang" or status_bbu in ["Berat Badan Kurang", "Berat Badan Sangat Kurang"]:
        return ("⚠️ INTERVENSI INTENSIF: Anak terindikasi mengalami Stunting/Gizi Kurang. Prioritaskan asupan "
                "Protein Hewani konsentrasi tinggi (telur, ikan, daging ayam) setiap hari. Lakukan konseling "
                "pemberian makan bayi dan anak (PMBA) di Posyandu terdekat.")

    # 5. Protokol Obesitas / Kelebihan Berat Badan
    if status_bbtb in ["Obesitas", "Gizi Lebih", "Berisiko Gizi Lebih"] or status_bbu == "Risiko Berat Badan Lebih":
        return ("ℹ️ SARAN EDUKASI: Batasi asupan makanan manis tinggi gula atau gorengan lemak jenuh. "
                "Tingkatkan aktivitas fisik motorik anak secara berkala dan jadwalkan diet gizi seimbang dengan ahli nutrisi.")

    # 6. Kondisi Optimal
    return "✅ KONDISI OPTIMAL: Pertumbuhan anak sangat baik dan normal. Pertahankan pola makan gizi seimbang serta rutin ke Posyandu setiap bulan."

# ========== FUNGSI PEMBUAT DIAGRAM ==========
def generate_chart(jk, umur, z_bbu, z_tbu, z_bbtb, status_bbu, status_tbu, status_bbtb):
    try:
        normal_ranges = {
            'BB/U': {'min': -2.0, 'max': 1.0},
            'TB/U': {'min': -2.0, 'max': 3.0},
            'BB/TB': {'min': -2.0, 'max': 1.0}
        }
        z_scores = [z_bbu, z_tbu, z_bbtb]
        labels = ['BB/U', 'TB/U', 'BB/TB']
        display_z = [float(np.clip(z, -6.0, 6.0)) for z in z_scores]

        fig, ax = plt.subplots(figsize=(8, 3.8), dpi=100)
        y_pos = range(len(labels))
        colors = []

        for i, label in enumerate(labels):
            low, high = normal_ranges[label]['min'], normal_ranges[label]['max']
            if low <= z_scores[i] <= high:
                colors.append('#38a169')  # Hijau normal
            elif z_scores[i] < -3.0 or z_scores[i] > 3.0:
                colors.append('#e53e3e')  # Merah kritis/ekstrem
            else:
                colors.append('#dd6b20')  # Oranye peringatan

        bars = ax.barh(y_pos, display_z, color=colors, height=0.55, alpha=0.85, edgecolor='black', linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10, fontweight='bold')
        ax.axvline(x=0, color='black', linewidth=1.0)
        ax.axvline(x=-2.0, color='#3182ce', linestyle='--', linewidth=1.0, label='Batas Normal (-2.0 SD)')
        ax.axvline(x=1.0, color='#d69e2e', linestyle=':', linewidth=1.0, label='Batas +1.0 SD')
        ax.set_xlabel('Z-Score (SD)', fontsize=9.5, fontweight='bold')
        ax.set_title(f'Status Pertumbuhan Z-Score Anak (JK: {jk}, Umur: {umur} bulan)', fontsize=11, fontweight='bold', color='#1a365d')
        ax.grid(axis='x', linestyle=':', alpha=0.6)

        for i, (bar, z) in enumerate(zip(bars, display_z)):
            actual_z = z_scores[i]
            x_text = z + 0.15 if actual_z >= 0 else z - 0.55
            ax.text(x_text, bar.get_y() + bar.get_height() / 2, f'{actual_z:+.2f}', va='center', fontsize=9, fontweight='bold', color='#0f2d59')

        ax.set_xlim(-5.5, 5.5)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return image_base64
    except Exception as e:
        logging.error(f"Error generating chart: {e}")
        return None

# ========== ENDPOINT PREDIKSI ==========
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model belum dimuat'}), 500

    data = request.get_json() or {}
    try:
        jk_raw = data.get('jk') or data.get('jenis_kelamin')
        if not jk_raw:
            return jsonify({'error': 'Parameter jenis kelamin (jk / jenis_kelamin) wajib diisi'}), 400
        jk = str(jk_raw).strip()
        
        umur_val = data.get('umur') if data.get('umur') is not None else data.get('umur_bulan')
        bb_val = data.get('bb') if data.get('bb') is not None else data.get('berat_badan')
        tb_val = data.get('tb') if data.get('tb') is not None else data.get('tinggi_badan')
        
        if umur_val is None or bb_val is None or tb_val is None:
            return jsonify({'error': 'Parameter umur, bb, dan tb wajib diisi'}), 400
            
        umur = float(umur_val)
        bb = float(bb_val)
        tb = float(tb_val)
    except (TypeError, ValueError) as e:
        return jsonify({'error': f'Format data tidak valid: {e}'}), 400

    # ---------- MAPPING JENIS KELAMIN ADAPTIF ----------
    map_to_who = {
        'L': 'L', 'l': 'L', 'Laki-laki': 'L', 'Male': 'L', 'LAKI-LAKI': 'L', 'M': 'L', 'm': 'L',
        'P': 'P', 'p': 'P', 'Perempuan': 'P', 'Female': 'P', 'F': 'P', 'PEREMPUAN': 'P', 'f': 'P'
    }

    le_classes = list(le.classes_) if le is not None else ['F', 'M']
    if set(le_classes) == {'L', 'P'}:
        map_to_model = map_to_who.copy()
    elif set(le_classes) == {'F', 'M'}:
        map_to_model = {
            'L': 'M', 'l': 'M', 'Laki-laki': 'M', 'Male': 'M', 'LAKI-LAKI': 'M', 'M': 'M', 'm': 'M',
            'P': 'F', 'p': 'F', 'Perempuan': 'F', 'Female': 'F', 'F': 'F', 'PEREMPUAN': 'F', 'f': 'F'
        }
    else:
        map_to_model = map_to_who.copy()

    if jk not in map_to_model:
        return jsonify({'error': f'Jenis Kelamin tidak dikenali: {jk}'}), 400

    jk_model = map_to_model[jk]
    jk_who = map_to_who[jk]

    if not (0 <= umur <= 60):
        return jsonify({'error': 'Umur harus antara 0-60 bulan'}), 400
    if tb > 250 or bb > 150 or tb < 5 or bb < 0.1:
        return jsonify({'error': 'Data tidak valid: nilai BB atau TB berada di luar rentang wajar pengukuran manusia.'}), 400

    # ---- 1. Hitung Z-score BB/U dan TB/U secara murni dari Tabel Bulanan WHO ----
    mean_bb, sd_bb, mean_tb, sd_tb = get_who_params(jk_who, umur)
    raw_z_bbu = (bb - mean_bb) / sd_bb if sd_bb > 0 else 0.0
    raw_z_tbu = (tb - mean_tb) / sd_tb if sd_tb > 0 else 0.0

    # ---- 2. Prediksi Multi-Output RF untuk Z-score BB/TB (Keluaran Murni) ----
    jk_enc = le.transform([jk_model])[0]
    input_df = pd.DataFrame([[jk_enc, umur, bb, tb]], columns=fitur_kolom)
    pred = model.predict(input_df)[0]
    raw_z_bbtb = float(pred[2])

    # ---- 3. Pemeriksaan Anomali Pra-Pembatasan (Perbaikan K5) ----
    is_anomaly = False
    triage_flag = "NORMAL"

    if (abs(raw_z_bbu) > 5.0 or
        abs(raw_z_tbu) > 5.0 or
        bb > 35.0 or
        tb < 38.0 or
        tb > 130.0 or
        (umur <= 6 and bb > 15.0)):
        is_anomaly = True
        triage_flag = "VERIFIKASI_PENGUKURAN_ULANG"

    # ---- 4. Pembatasan Terkendali [-5.0, +5.0] (TANPA TIMPA ±4.00) ----
    z_bbu = float(np.clip(raw_z_bbu, -5.0, 5.0))
    z_tbu = float(np.clip(raw_z_tbu, -5.0, 5.0))
    z_bbtb = float(np.clip(raw_z_bbtb, -5.0, 5.0))

    # ---- 5. Status Gizi & Saran Klinis ----
    if is_anomaly:
        status_bbu = "Perlu Verifikasi Data"
        status_tbu = "Perlu Verifikasi Data"
        status_bbtb = "Perlu Verifikasi Data"
    else:
        status_bbu = cek_status_bbu(z_bbu)
        status_tbu = cek_status_tbu(z_tbu)
        status_bbtb = cek_status_bbtb(z_bbtb)
    saran = dapatkan_saran_tindakan(status_bbu, status_tbu, status_bbtb, z_bbu, z_tbu, z_bbtb, is_anomaly)
    chart_b64 = generate_chart(jk, umur, z_bbu, z_tbu, z_bbtb, status_bbu, status_tbu, status_bbtb)

    response = {
        'jk': jk,
        'umur': umur,
        'bb': bb,
        'tb': tb,
        'is_anomaly': is_anomaly,
        'triage_flag': triage_flag,
        'raw_z_bbu': round(raw_z_bbu, 4),
        'raw_z_tbu': round(raw_z_tbu, 4),
        'raw_z_bbtb': round(raw_z_bbtb, 4),
        'z_bbu': round(z_bbu, 4),
        'z_tbu': round(z_tbu, 4),
        'z_bbtb': round(z_bbtb, 4),
        'status_bbu': status_bbu,
        'status_tbu': status_tbu,
        'status_bbtb': status_bbtb,
        'saran': saran,
        'chart_image': chart_b64
    }
    return jsonify(response)

# ========== ENDPOINT SIMPAN ==========
@app.route('/save', methods=['POST'])
def save_prediction():
    data = request.get_json()
    try:
        jk = data['jk']
        umur = float(data['umur'])
        bb = float(data['bb'])
        tb = float(data['tb'])
        z_bbu = float(data['z_bbu'])
        z_tbu = float(data['z_tbu'])
        z_bbtb = float(data['z_bbtb'])
        status_bbu = data['status_bbu']
        status_tbu = data['status_tbu']
        status_bbtb = data['status_bbtb']
        saran = data['saran']
    except KeyError as e:
        return jsonify({'error': f'Missing field: {e}'}), 400

    z_bbu = max(min(z_bbu, 99.99), -99.99)
    z_tbu = max(min(z_tbu, 99.99), -99.99)
    z_bbtb = max(min(z_bbtb, 99.99), -99.99)

    conn = get_db_connection()
    if conn is None:
        return jsonify({'error': 'Database connection failed'}), 500

    cursor = conn.cursor()
    try:
        cursor.execute("""
            ALTER TABLE ml 
            ADD COLUMN IF NOT EXISTS jk VARCHAR(10),
            ADD COLUMN IF NOT EXISTS umur_bln DECIMAL(5,1),
            ADD COLUMN IF NOT EXISTS berat_kg DECIMAL(5,2),
            ADD COLUMN IF NOT EXISTS tinggi_cm DECIMAL(5,2)
        """)
        conn.commit()
    except Error as e:
        logging.error(f"Alter table error: {e}")

    query_insert = """
    INSERT INTO ml (
        jk, umur_bln, berat_kg, tinggi_cm,
        prediksi_zscore_bbu, prediksi_zscore_tbu, prediksi_zscore_bbtb,
        status_bbu_ai, status_tbu_ai, status_bbtb_ai, saran_tindakan
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    valores = (
        jk, umur, bb, tb,
        z_bbu, z_tbu, z_bbtb,
        status_bbu, status_tbu, status_bbtb, saran
    )

    try:
        cursor.execute(query_insert, valores)
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({'message': 'Data saved successfully'}), 201
    except Error as e:
        conn.rollback()
        cursor.close()
        conn.close()
        return jsonify({'error': str(e)}), 500

# ========== FUNGSI PEMBUAT DIAGRAM EVALUASI 4-PANEL (GRID 2x2 JPIT) ==========
def generate_evaluation_chart(eval_data):
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=150)
        fig.patch.set_facecolor('white')

        # ---- Panel A: Perbandingan Rerata R2 Uji Terpisah (n = 7.962) ----
        ax_a = axes[0, 0]
        p_a = eval_data['panel_a']
        models_a = p_a['models']
        mean_r2_a = p_a['mean_r2']
        y_pos_a = np.arange(len(models_a))
        colors_a = ['#718096', '#4a5568', '#4299e1', '#3182ce', '#0f2d59', '#2b6cb0']
        bars_a = ax_a.barh(y_pos_a, mean_r2_a, color=colors_a, height=0.55, edgecolor='black', linewidth=0.6)
        ax_a.set_yticks(y_pos_a)
        ax_a.set_yticklabels(models_a, fontsize=9, fontweight='bold', color='#1a202c')
        ax_a.set_xlabel('Rerata Koefisien Determinasi (Mean R²)', fontsize=9, fontweight='bold', color='#2d3748')
        ax_a.set_xlim(0, 1.14)
        ax_a.set_title(f"{p_a['title']}\n{p_a['subtitle']}", fontsize=9.5, fontweight='bold', color='#0f2d59', pad=8)
        ax_a.grid(True, axis='x', linestyle=':', alpha=0.5)
        for bar in bars_a:
            w = bar.get_width()
            ax_a.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f'{w:.4f}', va='center', fontsize=8.5, fontweight='bold', color='#0f2d59')

        # ---- Panel B: Bobot MDI Data Bersih vs Data Mentah ----
        ax_b = axes[0, 1]
        p_b = eval_data['panel_b']
        feats_b = p_b['features']
        clean_imp = p_b['clean_importances']
        raw_imp = p_b['raw_importances']
        y_pos_b = np.arange(len(feats_b))
        bar_h = 0.35
        bars_b1 = ax_b.barh(y_pos_b + bar_h / 2, clean_imp, height=bar_h, label='Data Bersih (n = 31.846)', color='#102a43', edgecolor='black', linewidth=0.5)
        bars_b2 = ax_b.barh(y_pos_b - bar_h / 2, raw_imp, height=bar_h, label='Data Mentah (n = 40.071)', color='#a0aec0', edgecolor='black', linewidth=0.5)
        ax_b.set_yticks(y_pos_b)
        ax_b.set_yticklabels(feats_b, fontsize=9, fontweight='bold', color='#1a202c')
        ax_b.set_xlabel('Relative Importance Score (MDI)', fontsize=9, fontweight='bold', color='#2d3748')
        ax_b.set_xlim(0, 0.52)
        ax_b.set_title(f"{p_b['title']}\n{p_b['subtitle']}", fontsize=9.5, fontweight='bold', color='#0f2d59', pad=8)
        ax_b.legend(fontsize=8, loc='lower right', framealpha=0.9)
        ax_b.grid(True, axis='x', linestyle=':', alpha=0.5)
        for bar in bars_b1:
            w = bar.get_width()
            ax_b.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f'{w * 100:.1f}%', va='center', fontsize=8, fontweight='bold', color='#102a43')
        for bar in bars_b2:
            w = bar.get_width()
            ax_b.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f'{w * 100:.1f}%', va='center', fontsize=8, color='#4a5568')

        # ---- Panel C: Stratifikasi & Penyaringan Anomali (Skala Log) ----
        ax_c = axes[1, 0]
        p_c = eval_data['panel_c']
        cats_c = ['Data Normal\n(|Z| ≤ 3,0)', 'Kasus Ekstrem\n(3,0 < |Z| ≤ 5,0)', 'Anomali Tersaring\n(|Z| > 5,0 / Fisik)']
        counts_c = p_c['counts']
        colors_c = p_c.get('colors', ['#0f766e', '#d97706', '#b91c1c'])
        bars_c = ax_c.bar(cats_c, counts_c, color=colors_c, width=0.52, edgecolor='black', linewidth=0.6)
        ax_c.set_yscale('log')
        ax_c.set_ylim(50, 160000)
        ax_c.set_ylabel('Jumlah Data Anak (Skala Log)', fontsize=9, fontweight='bold', color='#2d3748')
        ax_c.set_title(f"{p_c['title']}\n{p_c['subtitle']}", fontsize=9.5, fontweight='bold', color='#0f2d59', pad=8)
        ax_c.grid(True, axis='y', linestyle=':', alpha=0.5)
        for bar, count, pct in zip(bars_c, counts_c, p_c['percentages']):
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h * 1.25, f'{count:,} baris\n({pct})', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#0f2d59')

        # ---- Panel D: Perbandingan R2 per Indikator ----
        ax_d = axes[1, 1]
        p_d = eval_data['panel_d']
        ind_d = p_d['indicators']
        rf_r2 = p_d['rf_multi_r2']
        hyb_r2 = p_d['hybrid_r2']
        x_pos_d = np.arange(len(ind_d))
        bar_w = 0.35
        bars_d1 = ax_d.bar(x_pos_d - bar_w / 2, rf_r2, width=bar_w, label='Multi-Output RF Murni', color='#4a90e2', edgecolor='black', linewidth=0.5)
        bars_d2 = ax_d.bar(x_pos_d + bar_w / 2, hyb_r2, width=bar_w, label='Hibrida WHO + Multi-Output RF', color='#102a43', edgecolor='black', linewidth=0.5)
        ax_d.set_xticks(x_pos_d)
        ax_d.set_xticklabels(ind_d, fontsize=9.5, fontweight='bold')
        ax_d.set_ylabel('Koefisien Determinasi (R²)', fontsize=9, fontweight='bold', color='#2d3748')
        ax_d.set_ylim(p_d.get('y_min', 0.945), p_d.get('y_max', 0.995))
        ax_d.set_title(f"{p_d['title']}\n{p_d['subtitle']}", fontsize=9.5, fontweight='bold', color='#0f2d59', pad=8)
        ax_d.legend(fontsize=8, loc='lower left', framealpha=0.9)
        ax_d.grid(True, axis='y', linestyle=':', alpha=0.5)
        for bar in bars_d1:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f'{h:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#2b6cb0')
        for bar in bars_d2:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f'{h:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#102a43')

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return image_base64
    except Exception as e:
        logging.error(f"Error generating 4-panel evaluation figure: {e}")
        return None

# ========== ENDPOINT EVALUASI ==========
@app.route('/evaluation', methods=['GET'])
def evaluation():
    metrics_path = os.path.join(BASE_DIR, 'evaluation_metrics.json')
    if not os.path.exists(metrics_path):
        return jsonify({
            'error': 'File evaluation_metrics.json tidak ditemukan. Silakan jalankan `python3 retrain.py` terlebih dahulu untuk melatih model dan menghitung metrik nyata.'
        }), 503

    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)

        chart_image_b64 = generate_evaluation_chart(eval_data)

        response_data = {
            **eval_data,
            'chart_image': chart_image_b64
        }
        return jsonify(response_data)
    except Exception as e:
        logging.error(f"Evaluation error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)
