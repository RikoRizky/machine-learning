import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WGS_DATA_PATH = os.path.join(BASE_DIR, 'wgsData.csv')

# Load WGS Reference Data
_wgs_cache = None

def get_wgs_data():
    global _wgs_cache
    if _wgs_cache is None:
        if not os.path.exists(WGS_DATA_PATH):
            raise FileNotFoundError(f"File referensi WHO wgsData.csv tidak ditemukan di {WGS_DATA_PATH}")
        _wgs_cache = pd.read_csv(WGS_DATA_PATH)
    return _wgs_cache

def normalize_gender(jk_input):
    """
    Normalisasi varian penulisan jenis kelamin (14+ varian).
    Mengembalikan tuple: (jk_standard, sex_code, model_jk)
    - jk_standard: 'L' atau 'P'
    - sex_code: 1 (Laki-laki) atau 2 (Perempuan) sesuai wgsData.csv
    - model_jk: 'M' atau 'F'
    """
    if jk_input is None:
        raise ValueError("Jenis kelamin tidak boleh kosong")
    
    val = str(jk_input).strip().lower()
    
    male_variants = {
        'l', 'laki-laki', 'laki - laki', 'lakilaki', 'laki', 
        'male', 'm', '1', 'pria', 'cowok'
    }
    female_variants = {
        'p', 'perempuan', 'female', 'f', '2', 
        'wanita', 'cewek'
    }
    
    if val in male_variants:
        return 'L', 1, 'M'
    elif val in female_variants:
        return 'P', 2, 'F'
    else:
        raise ValueError(f"Jenis kelamin tidak dikenali: '{jk_input}'. Gunakan L/P atau Male/Female.")

def calculate_exact_age_months(tgl_lahir, tgl_pendataan):
    """
    Hitung umur eksak dalam bulan berbasis hari: (tgl_pendataan - tgl_lahir).days / 30.4375
    """
    t_lahir = pd.to_datetime(tgl_lahir)
    t_pendataan = pd.to_datetime(tgl_pendataan)
    delta_days = (t_pendataan - t_lahir).days
    return float(delta_days / 30.4375)

def get_lms_params(indicator, sex_code, x_val):
    """
    Interpolasi parameter L, M, S dari tabel WHO 2006.
    indicator: 'wfa' (WAZ), 'hfa' (HAZ), 'wfh' (WHZ)
    sex_code: 1 (Male) atau 2 (Female)
    x_val: umur dalam bulan (wfa, hfa) atau tinggi badan dalam cm (wfh)
    """
    wgs = get_wgs_data()
    sub = wgs[(wgs['indicator'] == indicator) & (wgs['sex'] == sex_code)].sort_values('given')
    if len(sub) == 0:
        raise ValueError(f"Data WHO tidak ditemukan untuk indicator={indicator}, sex={sex_code}")
    
    given_vals = sub['given'].values
    l_vals = sub['l'].values
    m_vals = sub['m'].values
    s_vals = sub['s'].values
    
    # Interpolasi linier parameter L, M, S
    l = float(np.interp(x_val, given_vals, l_vals))
    m = float(np.interp(x_val, given_vals, m_vals))
    s = float(np.interp(x_val, given_vals, s_vals))
    return l, m, s

def calculate_who_zscore(indicator, sex_code, x_val, y_val):
    """
    Hitung Z-Score dengan transformasi Box-Cox WHO 2006 dan ekstensi linier restricted-tail
    khusus untuk WAZ dan WHZ saat |Z_LMS| > 3.0 SD.
    HAZ tidak menggunakan koreksi ekor karena L = 1.0000.
    """
    l, m, s = get_lms_params(indicator, sex_code, x_val)
    y = float(y_val)
    
    if m <= 0 or s <= 0:
        raise ValueError("Parameter M dan S harus bernilai positif")
    
    # Box-Cox standar
    if abs(l) < 1e-7:
        z_lms = np.log(y / m) / s
    else:
        z_lms = ((y / m) ** l - 1.0) / (l * s)
    
    # HAZ: L = 1.0000 -> Simetris, tidak ada koreksi ekor
    if indicator == 'hfa':
        return float(z_lms)
    
    # WAZ ('wfa') dan WHZ ('wfh'): Restricted-tail linear extension
    if z_lms > 3.0:
        sd3_pos = m * ((1.0 + l * s * 3.0) ** (1.0 / l)) if abs(l) >= 1e-7 else m * np.exp(3.0 * s)
        sd2_pos = m * ((1.0 + l * s * 2.0) ** (1.0 / l)) if abs(l) >= 1e-7 else m * np.exp(2.0 * s)
        diff_pos = sd3_pos - sd2_pos
        z_star = 3.0 + ((y - sd3_pos) / diff_pos)
        return float(z_star)
    elif z_lms < -3.0:
        sd3_neg = m * ((1.0 - l * s * 3.0) ** (1.0 / l)) if abs(l) >= 1e-7 else m * np.exp(-3.0 * s)
        sd2_neg = m * ((1.0 - l * s * 2.0) ** (1.0 / l)) if abs(l) >= 1e-7 else m * np.exp(-2.0 * s)
        diff_neg = sd2_neg - sd3_neg
        z_star = -3.0 + ((y - sd3_neg) / diff_neg)
        return float(z_star)
    else:
        return float(z_lms)

def calculate_all_who_zscores(sex_input, age_months, weight_kg, height_cm):
    """
    Menghitung Z-score WHO 2006 lengkap: WAZ, HAZ, WHZ.
    """
    _, sex_code, _ = normalize_gender(sex_input)
    age = float(age_months)
    bb = float(weight_kg)
    tb = float(height_cm)
    
    # Batasi x_val interpolasi ke rentang tabel jika sedikit di luar
    age_clamped = min(max(age, 0.0), 60.0)
    tb_clamped = min(max(tb, 45.0), 120.0)
    
    waz = calculate_who_zscore('wfa', sex_code, age_clamped, bb)
    haz = calculate_who_zscore('hfa', sex_code, age_clamped, tb)
    whz = calculate_who_zscore('wfh', sex_code, tb_clamped, bb)
    
    return {
        'waz': round(float(waz), 4),
        'haz': round(float(haz), 4),
        'whz': round(float(whz), 4)
    }

def check_who_plausibility(waz, haz, whz, bb, tb, age_months):
    """
    Evaluasi batas fisik balita dan WHO 2006 Plausibility Flags:
    - WAZ in [-6.0, 5.0]
    - HAZ in [-6.0, 6.0]
    - WHZ in [-5.0, 5.0]
    - BB: 1.5 <= bb <= 35.0 kg
    - TB: 38.0 <= tb <= 130.0 cm
    - Usia <= 6 bulan dengan BB > 15.0 kg tidak wajar
    """
    violations = []
    
    # Batas Fisik
    if bb < 1.5 or bb > 35.0:
        violations.append(f"Berat badan ({bb} kg) di luar batas fisik balita [1.5, 35.0] kg")
    if tb < 38.0 or tb > 130.0:
        violations.append(f"Tinggi badan ({tb} cm) di luar batas fisik balita [38.0, 130.0] cm")
    if age_months <= 6.0 and bb > 15.0:
        violations.append(f"Bayi usia <= 6 bulan ({age_months:.1f} bln) dengan BB > 15 kg ({bb} kg) tidak plausibel")
        
    # WHO 2006 Plausibility Flags
    if waz < -6.0 or waz > 5.0:
        violations.append(f"Z-score BB/U ({waz:+.2f}) melanggar batas plausibilitas WHO [-6.0, +5.0]")
    if haz < -6.0 or haz > 6.0:
        violations.append(f"Z-score TB/U ({haz:+.2f}) melanggar batas plausibilitas WHO [-6.0, +6.0]")
    if whz < -5.0 or whz > 5.0:
        violations.append(f"Z-score BB/TB ({whz:+.2f}) melanggar batas plausibilitas WHO [-5.0, +5.0]")
        
    is_anomaly = len(violations) > 0
    return is_anomaly, violations

def classify_status_bbu(z):
    """
    Klasifikasi Indeks Berat Badan menurut Umur (BB/U) - PMK No. 2 Tahun 2020:
    - z < -3.0          : Berat Badan Sangat Kurang
    - -3.0 <= z < -2.0  : Berat Badan Kurang
    - -2.0 <= z <= 1.0  : Berat Badan Normal
    - z > 1.0           : Risiko Berat Badan Lebih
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

def classify_status_tbu(z):
    """
    Klasifikasi Indeks Tinggi Badan menurut Umur (TB/U) - PMK No. 2 Tahun 2020:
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

def classify_status_bbtb(z):
    """
    Klasifikasi Indeks Berat Badan menurut Tinggi Badan (BB/TB) - PMK No. 2 Tahun 2020:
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

def evaluate_six_level_triage(waz, haz, whz, bb, tb, age_months, is_anomaly=None, violations=None):
    """
    Sistem Triase Enam Tingkat Berurutan (PMK No. 2/2020):
    1. Tingkat 1 – Verifikasi Pengukuran Ulang (Anomali fisik / plausibilitas WHO)
    2. Tingkat 2 – Gizi Buruk Akut (Kritis) (WHZ < -3.0 SD)
    3. Tingkat 3 – Stunting Berat Proporsional (HAZ < -3.0 SD dan WHZ >= -2.0 SD)
    4. Tingkat 4 – Gizi Kurang atau Pendek (HAZ/WHZ in [-3.0, -2.0) atau WAZ < -2.0 SD)
    5. Tingkat 5 – Risiko Gizi Lebih atau Obesitas (WHZ > +1.0 SD atau WAZ > +1.0 SD)
    6. Tingkat 6 – Kondisi Optimal (Normal) (seluruh indeks normal)
    """
    if is_anomaly is None or violations is None:
        is_anomaly, violations = check_who_plausibility(waz, haz, whz, bb, tb, age_months)
        
    z_w = round(float(waz), 2)
    z_h = round(float(haz), 2)
    z_wh = round(float(whz), 2)
    
    # 1. Tingkat 1 – Verifikasi Pengukuran Ulang
    if is_anomaly:
        has_severe_wasting_indication = (z_wh < -3.0 or z_w < -3.0)
        if has_severe_wasting_indication:
            saran = (
                "⚠️ TINGKAT 1 – VERIFIKASI PENGUKURAN ULANG: Nilai pengukuran melanggar batas biologis plausibilitas WHO "
                "atau batas fisik balita. Lakukan pengukuran ulang berat badan dan tinggi badan secara teliti. "
                "PERINGATAN SEGERA: Data terindikasi mengalami severe wasting (WHZ < -3.0 SD). "
                "Jika hasil pengukuran ulang mengonfirmasi nilai ini, anak wajib dirujuk segera ke Puskesmas/Rumah Sakit "
                "untuk penanganan gizi buruk darurat (F-75/F-100)!"
            )
        else:
            saran = (
                "⚠️ TINGKAT 1 – VERIFIKASI PENGUKURAN ULANG: Nilai pengukuran berada di luar batas biologis plausibilitas WHO "
                "atau rentang fisik balita wajar. Lakukan pengukuran ulang berat badan dan tinggi badan secara cermat "
                "sebelum menegakkan diagnosis atau intervensi klinis."
            )
        return {
            'level': 1,
            'name': 'Tingkat 1 – Verifikasi Pengukuran Ulang',
            'triage_flag': 'VERIFIKASI_PENGUKURAN_ULANG',
            'is_anomaly': True,
            'violations': violations,
            'saran': saran
        }
        
    # 2. Tingkat 2 – Gizi Buruk Akut (Kritis)
    if z_wh < -3.0:
        saran = (
            "🚨 TINGKAT 2 – GIZI BURUK AKUT (KRITIS): Anak mengalami gizi buruk akut (Severe Wasting, WHZ < -3.0 SD). "
            "Rujuk segera ke Puskesmas/Rumah Sakit untuk tata laksana gizi buruk terintegrasi. "
            "Berikan Formula 75 (F-75) pada fase stabilisasi, dilanjutkan Formula 100 (F-100) di bawah pengawasan dokter/tenaga medis, "
            "serta suplementasi mikronutrien lengkap."
        )
        return {
            'level': 2,
            'name': 'Tingkat 2 – Gizi Buruk Akut (Kritis)',
            'triage_flag': 'GIZI_BURUK_AKUT',
            'is_anomaly': False,
            'violations': [],
            'saran': saran
        }
        
    # 3. Tingkat 3 – Stunting Berat Proporsional
    if z_h < -3.0 and z_wh >= -2.0:
        saran = (
            "⚠️ TINGKAT 3 – STUNTING BERAT PROPORSIONAL: Anak terindikasi mengalami stunting berat kronis (HAZ < -3.0 SD) "
            "dengan proporsi berat terhadap tinggi badan masih normal (WHZ >= -2.0 SD, tidak mengalami wasting). "
            "Prioritaskan evaluasi medis berkala di Puskesmas, pemenuhan asupan protein hewani konsentrasi tinggi setiap hari "
            "(telur, ikan, ayam, daging), Pemberian Makanan Tambahan (PMT) berbasis pangan lokal, serta konseling PMBA (BUKAN formula F-75/F-100)."
        )
        return {
            'level': 3,
            'name': 'Tingkat 3 – Stunting Berat Proporsional',
            'triage_flag': 'STUNTING_BERAT_PROPORSIONAL',
            'is_anomaly': False,
            'violations': [],
            'saran': saran
        }
        
    # 4. Tingkat 4 – Gizi Kurang atau Pendek
    if (-3.0 <= z_h < -2.0) or (-3.0 <= z_wh < -2.0) or (z_w < -2.0):
        saran = (
            "⚠️ TINGKAT 4 – GIZI KURANG ATAU PENDEK: Anak terindikasi mengalami Gizi Kurang (BB/TB [-3.0, -2.0) SD), "
            "Pendek/Stunting (TB/U [-3.0, -2.0) SD), atau Berat Badan Kurang (BB/U < -2.0 SD). "
            "Prioritaskan asupan protein hewani setiap hari, makanan padat gizi, pemantauan kenaikan BB rutin di Posyandu, "
            "serta konseling pemberian makan bayi dan anak (PMBA)."
        )
        return {
            'level': 4,
            'name': 'Tingkat 4 – Gizi Kurang atau Pendek',
            'triage_flag': 'GIZI_KURANG_ATAU_PENDEK',
            'is_anomaly': False,
            'violations': [],
            'saran': saran
        }
        
    # 5. Tingkat 5 – Risiko Gizi Lebih atau Obesitas
    if z_wh > 1.0 or z_w > 1.0:
        saran = (
            "ℹ️ TINGKAT 5 – RISIKO GIZI LEBIH ATAU OBESITAS: Anak terindikasi mengalami kelebihan berat badan "
            "(BB/TB > +1.0 SD atau BB/U > +1.0 SD). Batasi makanan/minuman manis tinggi gula dan camilan gorengan tinggi lemak. "
            "Tingkatkan aktivitas fisik motorik anak secara berkala serta jadwalkan konsultasi pola gizi seimbang dengan nutrisionis."
        )
        return {
            'level': 5,
            'name': 'Tingkat 5 – Risiko Gizi Lebih atau Obesitas',
            'triage_flag': 'RISIKO_GIZI_LEBIH_OBESITAS',
            'is_anomaly': False,
            'violations': [],
            'saran': saran
        }
        
    # 6. Tingkat 6 – Kondisi Optimal (Normal)
    saran = (
        "✅ TINGKAT 6 – KONDISI OPTIMAL (NORMAL): Seluruh indeks pertumbuhan anak (BB/U, TB/U, BB/TB) berada dalam "
        "rentang normal sesuai standar WHO 2006 dan PMK No. 2 Tahun 2020. "
        "Pertahankan pola makan gizi seimbang, sanitasi bersih, dan pemantauan tumbuh kembang rutin setiap bulan di Posyandu."
    )
    return {
        'level': 6,
        'name': 'Tingkat 6 – Kondisi Optimal (Normal)',
        'triage_flag': 'OPTIMAL_NORMAL',
        'is_anomaly': False,
        'violations': [],
        'saran': saran
    }
