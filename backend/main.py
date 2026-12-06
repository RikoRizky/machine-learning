from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import mysql.connector
from mysql.connector import Error
import os
import io
import base64
import json
import logging

os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from who_lms import (
    calculate_all_who_zscores,
    check_who_plausibility,
    evaluate_six_level_triage,
    classify_status_bbu,
    classify_status_tbu,
    classify_status_bbtb,
    normalize_gender,
    calculate_exact_age_months,
    get_wgs_data,
    WGS_DATA_PATH
)

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== KONFIGURASI DATABASE ==========
DB_CONFIG = {
    'host': 'localhost',
    'database': 'kaggle',
    'user': 'root',
    'password': ''
}

def get_db_connection():
    params_list = [
        DB_CONFIG,
        {'host': '127.0.0.1', 'database': 'kaggle', 'user': 'root', 'password': '', 'port': 3306},
        {'unix_socket': '/Applications/XAMPP/xamppfiles/var/mysql/mysql.sock', 'database': 'kaggle', 'user': 'root', 'password': ''}
    ]
    for p in params_list:
        try:
            conn = mysql.connector.connect(**p)
            return conn
        except Error:
            continue
    return None

# ========== LOAD MODEL DAN ARTEFAK ML BERSIH ==========
fitur_kolom = ['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)']
target_kolom = ['Z-score BB/U', 'Z-score TB/U', 'Z-score BB/TB']

model = None
le = None
df_ml = None
y_pred = None

def load_ml_artifacts():
    global model, le, fitur_kolom, target_kolom, df_ml, y_pred
    model_path = os.path.join(BASE_DIR, 'model_rf_multi.pkl')
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, 'model_multi.pkl')
    
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            logging.info(f"Model Random Forest berhasil dimuat dari {model_path}")
        except Exception as e:
            logging.warning(f"Gagal memuat model RF: {e}. Fallback otomatis ke WHO LMS.")
            model = None
    else:
        logging.warning("File model RF tidak ditemukan. Berjalan dalam mode mandiri WHO LMS.")
        model = None

    le_path = os.path.join(BASE_DIR, 'le_jk_multi.pkl')
    if os.path.exists(le_path):
        try:
            le = joblib.load(le_path)
        except Exception:
            le = None

    fk_path = os.path.join(BASE_DIR, 'fitur_kolom.pkl')
    if os.path.exists(fk_path):
        try:
            fitur_kolom = joblib.load(fk_path)
        except Exception:
            pass

    tk_path = os.path.join(BASE_DIR, 'target_kolom.pkl')
    if os.path.exists(tk_path):
        try:
            target_kolom = joblib.load(tk_path)
        except Exception:
            pass

    df_path = os.path.join(BASE_DIR, 'df_ml_multi.pkl')
    if os.path.exists(df_path):
        try:
            df_ml = joblib.load(df_path)
        except Exception:
            pass

load_ml_artifacts()

# ========== FUNGSI PEMBUAT DIAGRAM Z-SCORE ==========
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
        ax.set_title(f'Status Pertumbuhan Z-Score Balita (JK: {jk}, Umur: {umur:.1f} bln)', fontsize=11, fontweight='bold', color='#1a365d')
        ax.grid(axis='x', linestyle=':', alpha=0.6)

        for i, (bar, z) in enumerate(zip(bars, display_z)):
            actual_z = z_scores[i]
            x_text = z + 0.15 if actual_z >= 0 else z - 0.55
            ax.text(x_text, bar.get_y() + bar.get_height() / 2, f'{actual_z:+.2f}', va='center', fontsize=9, fontweight='bold', color='#0f2d59')

        ax.set_xlim(-6.5, 6.5)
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

# ========== 1. ENDPOINT HEALTH ==========
@app.route('/health', methods=['GET'])
def health():
    # Cek tabel WHO LMS
    who_available = False
    who_records = 0
    try:
        wgs_df = get_wgs_data()
        who_available = True
        who_records = len(wgs_df)
    except Exception as e:
        logging.error(f"Health check WHO error: {e}")

    # Cek artefak RF
    model_path = os.path.join(BASE_DIR, 'model_rf_multi.pkl')
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, 'model_multi.pkl')
    rf_available = os.path.exists(model_path) and (model is not None)

    # Cek DB
    db_conn = get_db_connection()
    db_connected = db_conn is not None
    if db_conn:
        try:
            db_conn.close()
        except Exception:
            pass

    return jsonify({
        'status': 'healthy',
        'service': 'Skrining Status Gizi Balita (WHO 2006 LMS & Multi-Output RF)',
        'who_lms': {
            'available': who_available,
            'records': who_records,
            'path': WGS_DATA_PATH
        },
        'rf_model': {
            'available': rf_available,
            'path': model_path if os.path.exists(model_path) else None,
            'status': 'ready' if rf_available else 'offline_fallback_to_who'
        },
        'database': {
            'connected': db_connected,
            'target_table': 'ml'
        }
    }), 200

# ========== 2. ENDPOINT PREDICT ==========
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    
    # 1. Normalisasi Jenis Kelamin (14+ varian)
    jk_raw = data.get('jk') or data.get('jenis_kelamin') or data.get('gender')
    if not jk_raw:
        return jsonify({'error': 'Parameter jenis kelamin (jk / jenis_kelamin) wajib diisi'}), 400

    try:
        jk_standard, sex_code, model_jk = normalize_gender(jk_raw)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    # 2. Parsing Umur / Tanggal Lahir & Tanggal Pendataan
    tgl_lahir = data.get('tgl_lahir') or data.get('birth_date')
    tgl_pendataan = data.get('tgl_pendataan') or data.get('measurement_date')
    exact_age_used = False

    if tgl_lahir and tgl_pendataan:
        try:
            umur = calculate_exact_age_months(tgl_lahir, tgl_pendataan)
            exact_age_used = True
        except Exception as e:
            return jsonify({'error': f'Format tanggal tidak valid: {e}'}), 400
    else:
        umur_val = data.get('umur') if data.get('umur') is not None else (
            data.get('umur_bulan') if data.get('umur_bulan') is not None else data.get('usia')
        )
        if umur_val is None:
            return jsonify({'error': 'Parameter umur (bulan) atau pasangan (tgl_lahir, tgl_pendataan) wajib diisi'}), 400
        try:
            umur = float(umur_val)
        except (ValueError, TypeError):
            return jsonify({'error': 'Nilai umur harus berupa angka valid'}), 400

    # 3. Parsing BB dan TB
    bb_val = data.get('bb') if data.get('bb') is not None else data.get('berat_badan') or data.get('berat')
    tb_val = data.get('tb') if data.get('tb') is not None else data.get('tinggi_badan') or data.get('tinggi')
    if bb_val is None or tb_val is None:
        return jsonify({'error': 'Parameter berat badan (bb) dan tinggi badan (tb) wajib diisi'}), 400

    try:
        bb = float(bb_val)
        tb = float(tb_val)
    except (ValueError, TypeError):
        return jsonify({'error': 'Nilai BB dan TB harus berupa angka numerik valid'}), 400

    if umur < 0 or bb <= 0 or tb <= 0:
        return jsonify({'error': 'Nilai umur, berat, dan tinggi badan harus lebih besar dari 0'}), 400

    # 4. Mesin Utama: WHO 2006 LMS dengan Ekstensi Linier Restricted-Tail
    try:
        who_z = calculate_all_who_zscores(jk_standard, umur, bb, tb)
        raw_z_who_waz = who_z['waz']
        raw_z_who_haz = who_z['haz']
        raw_z_who_whz = who_z['whz']
    except Exception as e:
        return jsonify({'error': f'Gagal menghitung Z-score WHO LMS: {e}'}), 500

    # 5. Pemeriksaan Tambahan: Multi-Output Random Forest (Pembanding)
    rf_pred_waz = None
    rf_pred_haz = None
    rf_pred_whz = None
    rf_discrepancy = None
    engine_used = "WHO_2006_LMS_Primary"
    takeover_reason = "Umur eksak harian / Standar Emas WHO LMS"

    if model is not None:
        try:
            jk_enc = 1 if model_jk == 'M' else 0
            input_df = pd.DataFrame([[jk_enc, umur, bb, tb]], columns=['JK', 'Umur (bln)', 'Berat (kg)', 'Tinggi (cm)'])
            pred_rf = model.predict(input_df)[0]
            rf_pred_waz = round(float(pred_rf[0]), 4)
            rf_pred_haz = round(float(pred_rf[1]), 4)
            rf_pred_whz = round(float(pred_rf[2]), 4)

            disc_waz = round(abs(raw_z_who_waz - rf_pred_waz), 4)
            disc_haz = round(abs(raw_z_who_haz - rf_pred_haz), 4)
            disc_whz = round(abs(raw_z_who_whz - rf_pred_whz), 4)
            max_disc = max(disc_waz, disc_haz, disc_whz)

            rf_discrepancy = {
                'waz': disc_waz,
                'haz': disc_haz,
                'whz': disc_whz,
                'max': round(max_disc, 4)
            }

            # Tail Safety Guard & Take-over:
            # Ambil alih dari RF jika: WHZ < -2.0 SD atau |Z_WHO - Z_RF| > 1.0 SD
            if raw_z_who_whz < -2.0 or rf_pred_whz < -2.0:
                engine_used = "WHO_2006_LMS_Tail_Safety_Guard"
                takeover_reason = "Proteksi Ekor Wasting Kritis (WHZ < -2.0 SD) - WHO LMS Mengambil Alih"
            elif max_disc > 1.0:
                engine_used = "WHO_2006_LMS_Takeover_High_Discrepancy"
                takeover_reason = f"Perbedaan Model Signifikan ({max_disc:.2f} SD > 1.0 SD) - WHO LMS Mengambil Alih"
            else:
                engine_used = "Hibrida_WHO_LMS_dengan_Validasi_RF"
                takeover_reason = "Prediksi RF Sesuai Standar WHO LMS (|selisih| <= 1.0 SD)"
        except Exception as e:
            logging.warning(f"RF prediction error: {e}. Menggunakan WHO LMS murni.")
            engine_used = "WHO_2006_LMS_Fallback"
            takeover_reason = f"Eksepsi RF: {e}"
    else:
        engine_used = "WHO_2006_LMS_Mandiri"
        takeover_reason = "Model RF tidak aktif/dihapus (Fallback Otomatis WHO LMS)"

    # Nilai Z-score Utama yang digunakan untuk diagnosis
    active_raw_waz = raw_z_who_waz
    active_raw_haz = raw_z_who_haz
    active_raw_whz = raw_z_who_whz

    # 6. Pre-Clamping Anomaly Gate & Evaluasi Triase Enam Tingkat
    is_anomaly, violations = check_who_plausibility(
        active_raw_waz, active_raw_haz, active_raw_whz, bb, tb, umur
    )
    triage_info = evaluate_six_level_triage(
        active_raw_waz, active_raw_haz, active_raw_whz, bb, tb, umur,
        is_anomaly=is_anomaly, violations=violations
    )

    # 7. Status Gizi Indeks PMK No. 2 Tahun 2020
    if is_anomaly:
        status_bbu = "Perlu Verifikasi Data"
        status_tbu = "Perlu Verifikasi Data"
        status_bbtb = "Perlu Verifikasi Data"
    else:
        status_bbu = classify_status_bbu(active_raw_waz)
        status_tbu = classify_status_tbu(active_raw_haz)
        status_bbtb = classify_status_bbtb(active_raw_whz)

    # 8. Nilai Z-score untuk Visualisasi / Clamping Terkendali
    z_bbu = float(np.clip(active_raw_waz, -5.0, 5.0))
    z_tbu = float(np.clip(active_raw_haz, -5.0, 5.0))
    z_bbtb = float(np.clip(active_raw_whz, -5.0, 5.0))

    chart_b64 = generate_chart(jk_standard, umur, z_bbu, z_tbu, z_bbtb, status_bbu, status_tbu, status_bbtb)

    response = {
        'jk': jk_standard,
        'umur': round(umur, 2),
        'bb': bb,
        'tb': tb,
        'exact_age_used': exact_age_used,
        'engine_used': engine_used,
        'takeover_reason': takeover_reason,
        'is_anomaly': is_anomaly,
        'triage_level': triage_info['level'],
        'triage_name': triage_info['name'],
        'triage_flag': triage_info['triage_flag'],
        'violations': violations,
        'raw_z_bbu': round(active_raw_waz, 4),
        'raw_z_tbu': round(active_raw_haz, 4),
        'raw_z_bbtb': round(active_raw_whz, 4),
        'z_bbu': round(z_bbu, 4),
        'z_tbu': round(z_tbu, 4),
        'z_bbtb': round(z_bbtb, 4),
        'z_who': {
            'waz': round(raw_z_who_waz, 4),
            'haz': round(raw_z_who_haz, 4),
            'whz': round(raw_z_who_whz, 4)
        },
        'z_rf': {
            'waz': rf_pred_waz,
            'haz': rf_pred_haz,
            'whz': rf_pred_whz
        } if rf_pred_waz is not None else None,
        'rf_discrepancy': rf_discrepancy,
        'status_bbu': status_bbu,
        'status_tbu': status_tbu,
        'status_bbtb': status_bbtb,
        'saran': triage_info['saran'],
        'chart_image': chart_b64
    }
    return jsonify(response), 200

# ========== 3. ENDPOINT SIMPAN KE MYSQL ==========
@app.route('/save', methods=['POST'])
def save_prediction():
    data = request.get_json() or {}
    try:
        jk = str(data['jk']).strip()
        umur = float(data['umur'])
        bb = float(data['bb'])
        tb = float(data['tb'])
        z_bbu = float(data['z_bbu'])
        z_tbu = float(data['z_tbu'])
        z_bbtb = float(data['z_bbtb'])
        status_bbu = str(data['status_bbu'])
        status_tbu = str(data['status_tbu'])
        status_bbtb = str(data['status_bbtb'])
        saran = str(data['saran'])
    except KeyError as e:
        return jsonify({'error': f'Field {e} wajib disertakan'}), 400
    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Format data tidak valid: {e}'}), 400

    z_bbu = max(min(z_bbu, 99.99), -99.99)
    z_tbu = max(min(z_tbu, 99.99), -99.99)
    z_bbtb = max(min(z_bbtb, 99.99), -99.99)

    conn = get_db_connection()
    if conn is None:
        return jsonify({
            'error': 'Koneksi basis data MySQL gagal. Pastikan layanan MySQL berjalan.'
        }), 503

    cursor = conn.cursor()
    try:
        # Buat tabel ml jika belum ada
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ml (
                id INT AUTO_INCREMENT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                jk VARCHAR(10),
                umur_bln DECIMAL(5,1),
                berat_kg DECIMAL(5,2),
                tinggi_cm DECIMAL(5,2),
                prediksi_zscore_bbu DECIMAL(5,2),
                prediksi_zscore_tbu DECIMAL(5,2),
                prediksi_zscore_bbtb DECIMAL(5,2),
                status_bbu_ai VARCHAR(50),
                status_tbu_ai VARCHAR(50),
                status_bbtb_ai VARCHAR(50),
                saran_tindakan TEXT
            )
        """)
        conn.commit()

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
        cursor.execute(query_insert, valores)
        conn.commit()
        last_id = cursor.lastrowid
        cursor.close()
        conn.close()
        return jsonify({
            'message': 'Data skrining berhasil disimpan ke tabel ml',
            'id': last_id
        }), 201
    except Error as e:
        conn.rollback()
        cursor.close()
        conn.close()
        return jsonify({'error': f'MySQL query error: {e}'}), 500

# ========== FUNGSI PEMBUAT DIAGRAM EVALUASI 4-PANEL ==========
def generate_evaluation_chart(eval_data):
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=150)
        fig.patch.set_facecolor('white')

        # ---- Panel A: Perbandingan Rerata R2 5-Fold GroupKFold ----
        ax_a = axes[0, 0]
        p_a = eval_data['panel_a']
        models_a = p_a['models']
        mean_r2_a = p_a['mean_r2']
        y_pos_a = np.arange(len(models_a))
        colors_a = ['#718096', '#4a5568', '#d69e2e', '#e53e3e', '#3182ce', '#0f2d59']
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

        # ---- Panel B: Bobot Kepentingan Fitur MDI ----
        ax_b = axes[0, 1]
        p_b = eval_data['panel_b']
        feats_b = p_b['features']
        clean_imp = p_b['clean_importances']
        raw_imp = p_b['raw_importances']
        y_pos_b = np.arange(len(feats_b))
        bar_h = 0.35
        bars_b1 = ax_b.barh(y_pos_b + bar_h / 2, clean_imp, height=bar_h, label='Data Bersih (n = 40.026)', color='#102a43', edgecolor='black', linewidth=0.5)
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

        # ---- Panel C: Stratifikasi & Penyaringan Anomali ----
        ax_c = axes[1, 0]
        p_c = eval_data['panel_c']
        cats_c = ['Data Normal\n(|Z| ≤ 3,0)', 'Kasus Ekstrem Valid\n(3,0 < |Z|)', 'Anomali Tersaring\n(WHO 2006 / Fisik)']
        counts_c = p_c['counts']
        colors_c = p_c.get('colors', ['#0f766e', '#d97706', '#b91c1c'])
        bars_c = ax_c.bar(cats_c, counts_c, color=colors_c, width=0.52, edgecolor='black', linewidth=0.6)
        ax_c.set_yscale('log')
        ax_c.set_ylim(20, 160000)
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
        ax_d.set_ylim(p_d.get('y_min', 0.940), p_d.get('y_max', 1.000))
        ax_d.set_title(f"{p_d['title']}\n{p_d['subtitle']}", fontsize=9.5, fontweight='bold', color='#0f2d59', pad=8)
        ax_d.legend(fontsize=8, loc='lower left', framealpha=0.9)
        ax_d.grid(True, axis='y', linestyle=':', alpha=0.5)
        for bar in bars_d1:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.0008, f'{h:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#2b6cb0')
        for bar in bars_d2:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.0008, f'{h:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#102a43')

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

# ========== 4. ENDPOINT EVALUASI ==========
@app.route('/evaluation', methods=['GET'])
def evaluation():
    metrics_path = os.path.join(BASE_DIR, 'evaluation_metrics.json')
    eval_mode = request.args.get('mode', 'auto')

    if os.path.exists(metrics_path) and eval_mode != 'force_fallback':
        try:
            with open(metrics_path, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)

            chart_image_b64 = generate_evaluation_chart(eval_data)
            response_data = {
                **eval_data,
                'evaluation_mode': 'live_test_set',
                'chart_image': chart_image_b64
            }
            return jsonify(response_data), 200
        except Exception as e:
            logging.error(f"Error loading live evaluation metrics: {e}")

    # Static Fallback Mode jika file JSON belum dibuat atau terjadi kendala
    fallback_data = {
        'evaluation_mode': 'static_fallback',
        'metrics': {
            'mean_r2': 0.9695,
            'rmse': 0.1830,
            'mae': 0.1051,
            'medae': 0.0608
        },
        'targets_info': [
            {'name': 'BB/U (WAZ)', 'key': 'Z-score BB/U', 'r2': 0.9694, 'color': '#4a90e2'},
            {'name': 'TB/U (HAZ)', 'key': 'Z-score TB/U', 'r2': 0.9675, 'color': '#38b2ac'},
            {'name': 'BB/TB (WHZ)', 'key': 'Z-score BB/TB', 'r2': 0.9717, 'color': '#ed8936'}
        ],
        'scatter': {
            'BB/U (WAZ)': {'actual': [0.1, -1.2, 0.5], 'predicted': [0.12, -1.18, 0.49]},
            'TB/U (HAZ)': {'actual': [-0.5, -2.1, 1.0], 'predicted': [-0.48, -2.07, 0.98]},
            'BB/TB (WHZ)': {'actual': [0.2, 0.8, -1.5], 'predicted': [0.19, 0.82, -1.48]}
        },
        'feature_importance': {
            'features': ['Umur (bln)', 'Tinggi (cm)', 'Berat (kg)', 'Jenis Kelamin'],
            'importances': [0.3439, 0.3196, 0.3121, 0.0245],
            'colors': ['#718096', '#1d70b8', '#102a43', '#0e7490']
        },
        'outlier_distribution': {
            'total': 40071,
            'clean': 40026,
            'filtered': 45,
            'categories': ['Data Normal (|Z| ≤ 3,0)', 'Kasus Ekstrem Valid (3,0 < |Z|)', 'Anomali Tersaring (WHO/Fisik)'],
            'counts': [34649, 5377, 45],
            'percentages': ['86.5%', '13.4%', '0.11%']
        },
        'group_kfold': {
            'n_splits': 5,
            'clean_mean_r2': 0.9695,
            'clean_rmse': 0.1830,
            'clean_mae': 0.1051
        },
        'nadeau_bengio_test': {
            'baseline_model': 'Linear Regression',
            'mean_diff_rmse': 0.2944,
            'correction_factor_C': 0.4500,
            't_statistic': 125.1745,
            'degrees_of_freedom': 4,
            'p_value': 2.44e-08,
            'is_significant': True
        },
        'clinical_metrics_oof': {
            'severe_wasting': {
                'target': 'WHZ < -3.0 SD',
                'n_cases': 346,
                'rf_sensitivity': 0.4682,
                'rf_specificity': 0.9994,
                'hybrid_safeguard_sensitivity': 1.0000
            }
        }
    }
    return jsonify(fallback_data), 200

if __name__ == '__main__':
    app.run(debug=True, port=5001)
