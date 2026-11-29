import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { Bar } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  LinearScale,
  LogarithmicScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
  BarElement,
  CategoryScale,
} from 'chart.js';

ChartJS.register(
  LinearScale,
  LogarithmicScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
  BarElement,
  CategoryScale
);

// Plugin Panel A: Menampilkan angka 4 desimal di ujung horizontal bar
const barValuePluginA = {
  id: 'barValuePluginA',
  afterDatasetsDraw(chart) {
    if (chart.options.indexAxis !== 'y') return;
    const { ctx } = chart;
    const dataset = chart.data.datasets[0];
    const meta = chart.getDatasetMeta(0);
    if (!meta || meta.hidden) return;

    meta.data.forEach((element, index) => {
      const val = dataset.data[index];
      if (val === undefined || val === null) return;
      const text = Number(val).toFixed(4);
      ctx.save();
      ctx.font = 'bold 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
      ctx.fillStyle = '#0f2d59';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, element.x + 8, element.y);
      ctx.restore();
    });
  },
};

// Plugin Panel B: Menampilkan label persentase di ujung horizontal bar
const barPercentagePluginB = {
  id: 'barPercentagePluginB',
  afterDatasetsDraw(chart) {
    if (chart.options.indexAxis !== 'y') return;
    const { ctx } = chart;
    chart.data.datasets.forEach((dataset, dIdx) => {
      const meta = chart.getDatasetMeta(dIdx);
      if (!meta || meta.hidden) return;

      meta.data.forEach((element, index) => {
        const val = dataset.data[index];
        if (val === undefined || val === null) return;
        const text = `${(val * 100).toFixed(1)}%`;
        ctx.save();
        ctx.font = dIdx === 0
          ? 'bold 10px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
          : '10px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
        ctx.fillStyle = dIdx === 0 ? '#102a43' : '#4a5568';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(text, element.x + 6, element.y);
        ctx.restore();
      });
    });
  },
};

// Plugin Panel C: Menampilkan jumlah baris dan persentase di atas vertical bar
const outlierLabelsPluginC = {
  id: 'outlierLabelsPluginC',
  afterDatasetsDraw(chart) {
    if (chart.options.indexAxis === 'y') return;
    const { ctx } = chart;
    const dataset = chart.data.datasets[0];
    const meta = chart.getDatasetMeta(0);
    if (!meta || meta.hidden) return;

    meta.data.forEach((element, index) => {
      const val = dataset.data[index];
      if (val === undefined || val === null) return;
      const countText = `${Number(val).toLocaleString()} baris`;
      ctx.save();
      ctx.font = 'bold 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
      ctx.fillStyle = '#0f2d59';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(countText, element.x, element.y - 6);
      ctx.restore();
    });
  },
};

// Plugin Panel D: Menampilkan nilai R2 4 desimal di atas bar
const indicatorLabelsPluginD = {
  id: 'indicatorLabelsPluginD',
  afterDatasetsDraw(chart) {
    if (chart.options.indexAxis === 'y') return;
    const { ctx } = chart;
    chart.data.datasets.forEach((dataset, dIdx) => {
      const meta = chart.getDatasetMeta(dIdx);
      if (!meta || meta.hidden) return;

      meta.data.forEach((element, index) => {
        const val = dataset.data[index];
        if (val === undefined || val === null) return;
        const text = Number(val).toFixed(4);
        ctx.save();
        ctx.font = 'bold 10px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
        ctx.fillStyle = dIdx === 0 ? '#2b6cb0' : '#102a43';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(text, element.x, element.y - 4);
        ctx.restore();
      });
    });
  },
};

const EvaluationCharts = () => {
  const [evalData, setEvalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [viewMode, setViewMode] = useState('interactive'); // 'interactive' | 'image'

  useEffect(() => {
    axios
      .get('/evaluation')
      .then((res) => {
        if (res.data) {
          setEvalData(res.data);
          setError('');
        }
        setLoading(false);
      })
      .catch((err) => {
        const msg = err.response?.data?.error || 'Gagal memuat data evaluasi model. Pastikan server backend aktif dan python3 retrain.py telah dijalankan.';
        setError(msg);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="card" style={{ padding: '36px', textAlign: 'center', marginTop: '24px' }}>
        <p style={{ color: '#4a5568', fontSize: '1rem', fontWeight: 600 }}>
          ⏳ Memuat data evaluasi nyata dari model Machine Learning...
        </p>
      </div>
    );
  }

  if (error || !evalData) {
    return (
      <div className="card" style={{ padding: '30px', textAlign: 'center', marginTop: '24px', borderLeft: '4px solid #e53e3e' }}>
        <h3 style={{ color: '#e53e3e', marginTop: 0 }}>⚠️ Data Evaluasi Belum Tersedia</h3>
        <p style={{ color: '#4a5568' }}>{error}</p>
        <p style={{ fontSize: '0.9rem', color: '#718096' }}>
          Jalankan perintah berikut di terminal untuk melatih model dan membentuk file metrik nyata:
          <br />
          <code style={{ background: '#edf2f7', padding: '4px 8px', borderRadius: '4px', fontWeight: 'bold' }}>
            python3 retrain.py
          </code>
        </p>
      </div>
    );
  }

  const { panel_a, panel_b, panel_c, panel_d, chart_image } = evalData;

  // ===== CONFIG PANEL A: HORIZONTAL BAR 6 MODEL =====
  const barAData = {
    labels: panel_a.models,
    datasets: [
      {
        label: 'Rerata R²',
        data: panel_a.mean_r2,
        backgroundColor: [
          '#718096',
          '#4a5568',
          '#4299e1',
          '#3182ce',
          '#0f2d59',
          '#2b6cb0',
        ],
        borderRadius: 4,
        barThickness: 24,
      },
    ],
  };

  const barAOptions = {
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: { right: 55 } },
    scales: {
      x: {
        min: 0,
        max: 1.15,
        ticks: { stepSize: 0.2, font: { size: 10 }, color: '#4a5568' },
        title: {
          display: true,
          text: 'Rerata Koefisien Determinasi (Mean R²)',
          font: { size: 11, weight: 'bold' },
          color: '#2d3748',
        },
        grid: { color: 'rgba(0,0,0,0.06)' },
      },
      y: {
        grid: { display: false },
        ticks: { font: { size: 11, weight: '600' }, color: '#1a202c' },
      },
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          label: (context) => {
            const idx = context.dataIndex;
            const det = panel_a.details?.[idx];
            if (det) {
              return [
                `Mean R²: ${Number(det.mean_r2 || context.raw || 0).toFixed(4)}`,
                `BB/U R²: ${Number(det.r2_bbu || 0).toFixed(4)}`,
                `TB/U R²: ${Number(det.r2_tbu || 0).toFixed(4)}`,
                `BB/TB R²: ${Number(det.r2_bbtb || 0).toFixed(4)}`,
                `RMSE: ${Number(det.rmse || 0).toFixed(4)}`,
                `MAE: ${Number(det.mae || 0).toFixed(4)}`,
              ];
            }
            return `Mean R²: ${Number(context.raw || 0).toFixed(4)}`;
          },
        },
      },
    },
  };

  // ===== CONFIG PANEL B: GROUPED HORIZONTAL BAR MDI BERSIN VS MENTAH =====
  const barBData = {
    labels: panel_b.features,
    datasets: [
      {
        label: 'Data Bersih (n = 31.846)',
        data: panel_b.clean_importances,
        backgroundColor: '#102a43',
        borderRadius: 4,
        barThickness: 16,
      },
      {
        label: 'Data Mentah (n = 40.071)',
        data: panel_b.raw_importances,
        backgroundColor: '#cbd5e0',
        borderRadius: 4,
        barThickness: 16,
      },
    ],
  };

  const barBOptions = {
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: { right: 48 } },
    scales: {
      x: {
        min: 0,
        max: 0.52,
        ticks: {
          stepSize: 0.1,
          callback: (val) => val.toFixed(1),
          font: { size: 10 },
          color: '#4a5568',
        },
        title: {
          display: true,
          text: 'Relative Importance Score (MDI)',
          font: { size: 11, weight: 'bold' },
          color: '#2d3748',
        },
        grid: { color: 'rgba(0,0,0,0.06)' },
      },
      y: {
        grid: { display: false },
        ticks: { font: { size: 11, weight: '600' }, color: '#1a202c' },
      },
    },
    plugins: {
      legend: {
        position: 'bottom',
        labels: { boxWidth: 12, font: { size: 11, weight: '600' }, color: '#2d3748' },
      },
      tooltip: {
        callbacks: {
          label: (context) => `${context.dataset.label}: ${(context.raw * 100).toFixed(1)}%`,
        },
      },
    },
  };

  // ===== CONFIG PANEL C: BAR CHART SKALA LOG STRATIFIKASI OUTLIER =====
  const barCData = {
    labels: panel_c.categories,
    datasets: [
      {
        label: 'Jumlah Data Anak',
        data: panel_c.counts,
        backgroundColor: panel_c.colors || ['#0f766e', '#d97706', '#b91c1c'],
        borderRadius: 4,
        barThickness: 48,
      },
    ],
  };

  const barCOptions = {
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: { top: 26 } },
    scales: {
      x: {
        grid: { display: false },
        ticks: { font: { size: 10, weight: '600' }, color: '#2d3748' },
      },
      y: {
        type: 'logarithmic',
        min: 50,
        max: 160000,
        ticks: {
          callback: (val) => {
            if (val === 100) return '10²';
            if (val === 1000) return '10³';
            if (val === 10000) return '10⁴';
            if (val === 100000) return '10⁵';
            return null;
          },
          font: { size: 10 },
          color: '#4a5568',
        },
        title: {
          display: true,
          text: 'Jumlah Data Anak (Skala Log)',
          font: { size: 11, weight: 'bold' },
          color: '#2d3748',
        },
        grid: { color: 'rgba(0,0,0,0.06)' },
      },
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          label: (context) => {
            const idx = context.dataIndex;
            const pct = panel_c.percentages?.[idx] || '';
            return `Jumlah: ${Number(context.raw).toLocaleString()} baris (${pct})`;
          },
        },
      },
    },
  };

  // ===== CONFIG PANEL D: GROUPED BAR CHART R2 PER INDIKATOR =====
  const barDData = {
    labels: panel_d.indicators,
    datasets: [
      {
        label: 'Multi-Output RF Murni',
        data: panel_d.rf_multi_r2,
        backgroundColor: '#4a90e2',
        borderRadius: 4,
        barThickness: 34,
      },
      {
        label: 'Hibrida WHO + Multi RF',
        data: panel_d.hybrid_r2,
        backgroundColor: '#102a43',
        borderRadius: 4,
        barThickness: 34,
      },
    ],
  };

  const barDOptions = {
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: { top: 24 } },
    scales: {
      x: {
        grid: { display: false },
        ticks: { font: { size: 11, weight: 'bold' }, color: '#1a202c' },
      },
      y: {
        min: panel_d.y_min || 0.945,
        max: panel_d.y_max || 0.995,
        ticks: {
          stepSize: 0.01,
          callback: (val) => val.toFixed(3),
          font: { size: 10 },
          color: '#4a5568',
        },
        title: {
          display: true,
          text: 'Koefisien Determinasi (R²)',
          font: { size: 11, weight: 'bold' },
          color: '#2d3748',
        },
        grid: { color: 'rgba(0,0,0,0.06)' },
      },
    },
    plugins: {
      legend: {
        position: 'bottom',
        labels: { boxWidth: 12, font: { size: 11, weight: '600' }, color: '#2d3748' },
      },
      tooltip: {
        callbacks: {
          label: (context) => `${context.dataset.label}: ${Number(context.raw).toFixed(4)}`,
        },
      },
    },
  };

  return (
    <div style={{ marginTop: '24px' }}>
      {/* Header Minimalis dengan Switcher Tab */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
        <h2 className="section-title" style={{ margin: 0 }}>
          📊 Diagram Evaluasi Model (Gambar 3 Naskah JPIT)
        </h2>

        {chart_image && (
          <div style={{ display: 'inline-flex', background: '#edf2f7', padding: '3px', borderRadius: '8px', gap: '3px' }}>
            <button
              type="button"
              onClick={() => setViewMode('interactive')}
              style={{
                border: 'none',
                background: viewMode === 'interactive' ? '#fff' : 'transparent',
                color: viewMode === 'interactive' ? '#2b6cb0' : '#718096',
                fontWeight: 600,
                padding: '6px 14px',
                borderRadius: '6px',
                fontSize: '0.82rem',
                cursor: 'pointer',
                boxShadow: viewMode === 'interactive' ? '0 1px 4px rgba(0,0,0,0.08)' : 'none',
              }}
            >
              Interaktif (Grid 2x2)
            </button>
            <button
              type="button"
              onClick={() => setViewMode('image')}
              style={{
                border: 'none',
                background: viewMode === 'image' ? '#fff' : 'transparent',
                color: viewMode === 'image' ? '#2b6cb0' : '#718096',
                fontWeight: 600,
                padding: '6px 14px',
                borderRadius: '6px',
                fontSize: '0.82rem',
                cursor: 'pointer',
                boxShadow: viewMode === 'image' ? '0 1px 4px rgba(0,0,0,0.08)' : 'none',
              }}
            >
              Gambar Asli (Base64 2x2)
            </button>
          </div>
        )}
      </div>

      {viewMode === 'interactive' ? (
        /* GRID 2x2 (4 PANEL DIAGRAM) */
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))', gap: '20px' }}>
          {/* DIAGRAM PANEL A */}
          <div className="card" style={{ padding: '18px' }}>
            <div style={{ textAlign: 'center', marginBottom: '12px' }}>
              <div style={{ fontWeight: 700, fontSize: '0.94rem', color: '#0f2d59' }}>
                {panel_a.title}
              </div>
              <div style={{ fontSize: '0.78rem', color: '#2b6cb0', fontWeight: 600, marginTop: '2px' }}>
                {panel_a.subtitle}
              </div>
            </div>
            <div style={{ height: '340px', width: '100%', position: 'relative' }}>
              <Bar data={barAData} options={barAOptions} plugins={[barValuePluginA]} />
            </div>
          </div>

          {/* DIAGRAM PANEL B */}
          <div className="card" style={{ padding: '18px' }}>
            <div style={{ textAlign: 'center', marginBottom: '12px' }}>
              <div style={{ fontWeight: 700, fontSize: '0.94rem', color: '#0f2d59' }}>
                {panel_b.title}
              </div>
              <div style={{ fontSize: '0.78rem', color: '#2b6cb0', fontWeight: 600, marginTop: '2px' }}>
                {panel_b.subtitle}
              </div>
            </div>
            <div style={{ height: '340px', width: '100%', position: 'relative' }}>
              <Bar data={barBData} options={barBOptions} plugins={[barPercentagePluginB]} />
            </div>
          </div>

          {/* DIAGRAM PANEL C */}
          <div className="card" style={{ padding: '18px' }}>
            <div style={{ textAlign: 'center', marginBottom: '12px' }}>
              <div style={{ fontWeight: 700, fontSize: '0.94rem', color: '#0f2d59' }}>
                {panel_c.title}
              </div>
              <div style={{ fontSize: '0.78rem', color: '#2b6cb0', fontWeight: 600, marginTop: '2px' }}>
                {panel_c.subtitle}
              </div>
            </div>
            <div style={{ height: '340px', width: '100%', position: 'relative' }}>
              <Bar data={barCData} options={barCOptions} plugins={[outlierLabelsPluginC]} />
            </div>
          </div>

          {/* DIAGRAM PANEL D */}
          <div className="card" style={{ padding: '18px' }}>
            <div style={{ textAlign: 'center', marginBottom: '12px' }}>
              <div style={{ fontWeight: 700, fontSize: '0.94rem', color: '#0f2d59' }}>
                {panel_d.title}
              </div>
              <div style={{ fontSize: '0.78rem', color: '#2b6cb0', fontWeight: 600, marginTop: '2px' }}>
                {panel_d.subtitle}
              </div>
            </div>
            <div style={{ height: '340px', width: '100%', position: 'relative' }}>
              <Bar data={barDData} options={barDOptions} plugins={[indicatorLabelsPluginD]} />
            </div>
          </div>
        </div>
      ) : (
        /* MODE GAMBAR ASLI 2x2 PUBLIKASI */
        <div className="card" style={{ padding: '20px', textAlign: 'center' }}>
          {chart_image ? (
            <img
              src={`data:image/png;base64,${chart_image}`}
              alt="Gambar 3: Evaluasi Kinerja Model Prediksi Status Gizi Balita (JPIT)"
              style={{
                maxWidth: '100%',
                height: 'auto',
                borderRadius: '8px',
                display: 'block',
                margin: '0 auto',
                boxShadow: '0 4px 14px rgba(0,0,0,0.08)',
              }}
            />
          ) : (
            <div style={{ padding: '40px', color: '#718096' }}>Memuat gambar diagram...</div>
          )}
        </div>
      )}
    </div>
  );
};

export default EvaluationCharts;
