import os
import sys
import unittest
import shutil

# Tambahkan backend ke path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, 'backend')
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from who_lms import (
    calculate_all_who_zscores,
    check_who_plausibility,
    evaluate_six_level_triage,
    normalize_gender,
    calculate_exact_age_months
)
import main
from main import app

class TestNutritionScreeningSystem(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    # =========================================================================
    # 1. VERIFIKASI WAJIB: KASUS NORMAL (L, 24 BLN, 12.2 KG, 87.8 CM) -> TINGKAT 6
    # =========================================================================
    def test_normal_case_optimal_growth(self):
        payload = {
            'jk': 'L',
            'umur': 24,
            'bb': 12.2,
            'tb': 87.8
        }
        res = self.client.post('/predict', json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        self.assertEqual(data['triage_level'], 6)
        self.assertIn('Kondisi Optimal', data['triage_name'])
        self.assertFalse(data['is_anomaly'])
        self.assertEqual(data['status_bbu'], 'Berat Badan Normal')
        self.assertEqual(data['status_tbu'], 'Normal')
        self.assertEqual(data['status_bbtb'], 'Gizi Baik (Normal)')
        self.assertIn('KONDISI OPTIMAL', data['saran'])

    # =========================================================================
    # 2. VERIFIKASI WAJIB: KASUS EKSTREM LOG 582 (P, 22 BLN, 7.0 KG, 90.0 CM)
    #    WHO LMS WHZ ≈ -6.34 SD, MEMICU TINGKAT 1 DENGAN PERINGATAN SEGERA
    # =========================================================================
    def test_extreme_case_log_582(self):
        payload = {
            'jk': 'P',
            'umur': 22,
            'bb': 7.0,
            'tb': 90.0
        }
        res = self.client.post('/predict', json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        # Cek nilai WHO LMS WHZ mendekati -6.34 SD (bukan -3.57 SD seperti RF lama)
        raw_whz = data['raw_z_bbtb']
        self.assertAlmostEqual(raw_whz, -6.34, delta=0.06)

        # Memicu Tingkat 1 (Verifikasi Pengukuran Ulang) karena melanggar batas plausibilitas WHO WHZ [-5, 5]
        self.assertEqual(data['triage_level'], 1)
        self.assertIn('Verifikasi Pengukuran Ulang', data['triage_name'])
        self.assertTrue(data['is_anomaly'])

        # Sertakan peringatan rujukan segera jika severe wasting terkonfirmasi saat ukur ulang
        saran = data['saran'].lower()
        self.assertTrue('severe wasting' in saran or 'gizi buruk' in saran)
        self.assertTrue('rujuk' in saran or 'puskesmas' in saran or 'rumah sakit' in saran)

    # =========================================================================
    # 3. VERIFIKASI WAJIB: ANOMALI FISIK BARIS 40035 (L, 0 BLN, 28.0 KG, 48.0 CM)
    #    MEMICU TINGKAT 1 (VERIFIKASI PENGUKURAN ULANG)
    # =========================================================================
    def test_physical_anomaly_row_40035(self):
        payload = {
            'jk': 'L',
            'umur': 0,
            'bb': 28.0,
            'tb': 48.0
        }
        res = self.client.post('/predict', json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        self.assertEqual(data['triage_level'], 1)
        self.assertIn('Verifikasi Pengukuran Ulang', data['triage_name'])
        self.assertTrue(data['is_anomaly'])
        self.assertGreater(len(data['violations']), 0)
        # Violations menangkap berat badan tidak wajar pada usia 0 bulan
        violations_text = ' '.join(data['violations']).lower()
        self.assertTrue('<= 6 bulan' in violations_text or '28' in violations_text or 'plausibilitas' in violations_text)

    # =========================================================================
    # 4. VERIFIKASI 6 TINGKAT TRIASE BERURUTAN (PMK NO. 2/2020)
    # =========================================================================
    def test_six_levels_of_triage(self):
        # Tingkat 1: Anomali (misal TB < 38 cm)
        r1 = self.client.post('/predict', json={'jk': 'L', 'umur': 12, 'bb': 8.0, 'tb': 30.0})
        self.assertEqual(r1.get_json()['triage_level'], 1)

        # Tingkat 2: Gizi Buruk Akut (WHZ < -3.0 SD tanpa melanggar plausibilitas eksternal [-5, 5])
        # P, 24 bln, 85 cm, BB 8.5 kg -> WHZ = -3.45 SD
        r2 = self.client.post('/predict', json={'jk': 'P', 'umur': 24, 'bb': 8.5, 'tb': 85.0})
        d2 = r2.get_json()
        self.assertEqual(d2['triage_level'], 2)
        self.assertIn('Gizi Buruk Akut', d2['triage_name'])
        self.assertIn('F-75', d2['saran'])

        # Tingkat 3: Stunting Berat Proporsional (HAZ < -3.0 SD dan WHZ >= -2.0 SD)
        # L, 36 bln (mean TB ~96 cm), TB = 84 cm (HAZ < -3.0 SD), BB = 12.0 kg (WHZ proporsional normal)
        r3 = self.client.post('/predict', json={'jk': 'L', 'umur': 36, 'bb': 12.0, 'tb': 84.0})
        d3 = r3.get_json()
        self.assertEqual(d3['triage_level'], 3)
        self.assertIn('Stunting Berat Proporsional', d3['triage_name'])
        self.assertIn('BUKAN formula F-75/F-100', d3['saran'])

        # Tingkat 4: Gizi Kurang atau Pendek (HAZ in [-3, -2))
        # L, 24 bln, TB = 79.5 cm (HAZ ~ -2.49 SD), BB = 11.5 kg
        r4 = self.client.post('/predict', json={'jk': 'L', 'umur': 24, 'bb': 11.5, 'tb': 79.5})
        d4 = r4.get_json()
        self.assertEqual(d4['triage_level'], 4)
        self.assertIn('Gizi Kurang atau Pendek', d4['triage_name'])
        self.assertEqual(d4['triage_level'], 4)
        self.assertIn('Gizi Kurang atau Pendek', d4['triage_name'])

        # Tingkat 5: Risiko Gizi Lebih / Obesitas (WHZ > 1.0 SD)
        # L, 24 bln, TB = 87.8 cm, BB = 14.5 kg (WHZ > 1.5 SD)
        r5 = self.client.post('/predict', json={'jk': 'L', 'umur': 24, 'bb': 14.5, 'tb': 87.8})
        d5 = r5.get_json()
        self.assertEqual(d5['triage_level'], 5)
        self.assertIn('Risiko Gizi Lebih atau Obesitas', d5['triage_name'])

        # Tingkat 6: Kondisi Optimal (Normal)
        r6 = self.client.post('/predict', json={'jk': 'L', 'umur': 24, 'bb': 12.2, 'tb': 87.8})
        d6 = r6.get_json()
        self.assertEqual(d6['triage_level'], 6)
        self.assertIn('Kondisi Optimal', d6['triage_name'])

    # =========================================================================
    # 5. NORMALISASI 14+ VARIAN PENULISAN JENIS KELAMIN
    # =========================================================================
    def test_gender_variants_normalization(self):
        male_cases = ['L', 'l', 'Laki-laki', 'laki-laki', 'LAKI-LAKI', 'Male', 'male', 'M', 'm', '1', 'Pria']
        female_cases = ['P', 'p', 'Perempuan', 'perempuan', 'PEREMPUAN', 'Female', 'female', 'F', 'f', '2', 'Wanita']

        for m in male_cases:
            std, code, model_jk = normalize_gender(m)
            self.assertEqual(std, 'L')
            self.assertEqual(code, 1)
            self.assertEqual(model_jk, 'M')

        for f in female_cases:
            std, code, model_jk = normalize_gender(f)
            self.assertEqual(std, 'P')
            self.assertEqual(code, 2)
            self.assertEqual(model_jk, 'F')

    # =========================================================================
    # 6. PERHITUNGAN UMUR EKSAK BERBASIS TANGGAL LAHIR & TANGGAL PENDATAAN
    # =========================================================================
    def test_exact_age_calculation(self):
        tgl_lahir = '2022-01-01'
        tgl_pendataan = '2024-01-01'
        exact_age = calculate_exact_age_months(tgl_lahir, tgl_pendataan)
        expected_age = 730 / 30.4375
        self.assertAlmostEqual(exact_age, expected_age, delta=0.01)

        # Lewat endpoint /predict
        res = self.client.post('/predict', json={
            'jk': 'L',
            'tgl_lahir': tgl_lahir,
            'tgl_pendataan': tgl_pendataan,
            'bb': 12.0,
            'tb': 87.0
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data['exact_age_used'])
        self.assertAlmostEqual(data['umur'], round(expected_age, 2), delta=0.05)

    # =========================================================================
    # 7. SELURUH 4 ENDPOINT FLASK MERESPONS DENGAN SKEMA JSON KONSISTEN
    # =========================================================================
    def test_all_four_endpoints_response_and_schema(self):
        # 1. GET /health
        r_h = self.client.get('/health')
        self.assertEqual(r_h.status_code, 200)
        dh = r_h.get_json()
        self.assertEqual(dh['status'], 'healthy')
        self.assertTrue('who_lms' in dh)
        self.assertTrue('rf_model' in dh)
        self.assertTrue(dh['who_lms']['available'])

        # 2. POST /predict
        r_p = self.client.post('/predict', json={'jk': 'P', 'umur': 18, 'bb': 10.2, 'tb': 81.5})
        self.assertEqual(r_p.status_code, 200)
        dp = r_p.get_json()
        for field in ['jk', 'umur', 'bb', 'tb', 'z_bbu', 'z_tbu', 'z_bbtb', 'raw_z_bbu', 'raw_z_tbu', 'raw_z_bbtb',
                      'status_bbu', 'status_tbu', 'status_bbtb', 'triage_level', 'triage_name', 'saran', 'chart_image']:
            self.assertIn(field, dp)

        # 3. POST /save (menangani graceful fallback jika DB offline)
        r_s = self.client.post('/save', json={
            'jk': 'P', 'umur': 18, 'bb': 10.2, 'tb': 81.5,
            'z_bbu': 0.1, 'z_tbu': -0.2, 'z_bbtb': 0.3,
            'status_bbu': 'Berat Badan Normal',
            'status_tbu': 'Normal',
            'status_bbtb': 'Gizi Baik (Normal)',
            'saran': 'Kondisi optimal'
        })
        self.assertIn(r_s.status_code, [201, 503])
        self.assertTrue('message' in r_s.get_json() or 'error' in r_s.get_json())

        # 4. GET /evaluation (live_test_set dan static_fallback)
        r_e = self.client.get('/evaluation')
        self.assertEqual(r_e.status_code, 200)
        de = r_e.get_json()
        self.assertIn(de['evaluation_mode'], ['live_test_set', 'static_fallback'])
        self.assertTrue('metrics' in de)
        self.assertTrue('targets_info' in de)

        r_ef = self.client.get('/evaluation?mode=force_fallback')
        self.assertEqual(r_ef.status_code, 200)
        self.assertEqual(r_ef.get_json()['evaluation_mode'], 'static_fallback')

    # =========================================================================
    # 8. FALLBACK OTOMATIS KE WHO LMS KETIKA ARTEFAK .PKL RF DIHAPUS / TIDAK ADA
    # =========================================================================
    def test_automatic_fallback_when_rf_model_deleted(self):
        model_path = os.path.join(BACKEND_DIR, 'model_rf_multi.pkl')
        model_multi_path = os.path.join(BACKEND_DIR, 'model_multi.pkl')
        backup_path = os.path.join(BACKEND_DIR, 'model_rf_multi.pkl.bak')
        backup_multi_path = os.path.join(BACKEND_DIR, 'model_multi.pkl.bak')

        # Backup sementara
        if os.path.exists(model_path):
            shutil.move(model_path, backup_path)
        if os.path.exists(model_multi_path):
            shutil.move(model_multi_path, backup_multi_path)

        try:
            # Muat ulang artefak dalam kondisi tanpa model
            main.load_ml_artifacts()
            self.assertIsNone(main.model)

            # Cek endpoint /health
            r_health = self.client.get('/health')
            self.assertEqual(r_health.status_code, 200)
            dh = r_health.get_json()
            self.assertFalse(dh['rf_model']['available'])
            self.assertEqual(dh['rf_model']['status'], 'offline_fallback_to_who')

            # Cek endpoint /predict: tetap merespons 200 tanpa error dan fallback ke WHO LMS
            r_pred = self.client.post('/predict', json={'jk': 'L', 'umur': 24, 'bb': 12.2, 'tb': 87.8})
            self.assertEqual(r_pred.status_code, 200)
            dp = r_pred.get_json()
            self.assertEqual(dp['triage_level'], 6)
            self.assertIn('WHO_2006_LMS_Mandiri', dp['engine_used'])
            self.assertIsNone(dp['z_rf'])
            self.assertIsNotNone(dp['z_who'])
            self.assertAlmostEqual(dp['z_bbu'], 0.0349, delta=0.01)

            # Cek endpoint /evaluation: tetap merespons 200
            r_eval = self.client.get('/evaluation')
            self.assertEqual(r_eval.status_code, 200)

        finally:
            # Kembalikan file model
            if os.path.exists(backup_path):
                shutil.move(backup_path, model_path)
            if os.path.exists(backup_multi_path):
                shutil.move(backup_multi_path, model_multi_path)
            main.load_ml_artifacts()
            self.assertIsNotNone(main.model)

if __name__ == '__main__':
    unittest.main()
