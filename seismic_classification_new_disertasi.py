#!/usr/bin/env python3
"""
=============================================================================
Machine Learning 9des — Seismic Event Classification Pipeline
4060_ML_2026 — Konversi dari Jupyter Notebook ke standalone Python script

Penggunaan (one-click full pipeline):
    python "machine learning 9des.py" --mode all \
        --data_dir /path/to/mseed_folder \
        --output_csv /path/to/output.csv \
        --model_output /path/to/models \
        --output_plots /path/to/plots

Atau jalankan per tahap:
    python "machine learning 9des.py" --mode extract --data_dir ... --output_csv ...
    python "machine learning 9des.py" --mode train   --output_csv ... --model_output ...
    python "machine learning 9des.py" --mode evaluate --output_csv ... --model_output ...
=============================================================================
"""

import argparse
import os
import sys
import warnings
import json

warnings.filterwarnings("ignore")

# ===========================================================================
# IMPORTS
# ===========================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from collections import defaultdict
from scipy.stats import skew, kurtosis
from scipy.fft import fft, fftfreq
from scipy.signal import correlate as scipy_correlate, correlation_lags, resample_poly

# ObsPy
from obspy import read, Stream
from obspy.signal.cross_correlation import correlate, xcorr_max


# Scikit-learn
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedGroupKFold,
    GridSearchCV, RandomizedSearchCV, cross_val_score, learning_curve
)
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc,
    precision_recall_fscore_support, accuracy_score,  balanced_accuracy_score,
    make_scorer, f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.utils import resample
from sklearn.inspection import permutation_importance


# Imbalanced-learn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# XGBoost
from xgboost import XGBClassifier


# ===========================================================================
# KOORDINAT STASIUN DEFAULT (Merapi Array)
# Dapat di-override via argumen --station_coords (JSON string atau path file)
# ===========================================================================
DEFAULT_STATION_COORDS = {
    "RE5DE": (-7.692254, 110.438530),
    "R6940": (-7.692179, 110.441112),
    "R265F": (-7.694289, 110.438976),
    "R7D17": (-7.693931, 110.441316),
    "R0279": (-7.691258, 110.440031)
}

# Label kelas seismik yang valid (nama subfolder di dalam data_dir)
VALID_LABELS = ["Multiphase", "Rockfall", "VTB", "Regional_Earthquake"]

SEED = 42
np.random.seed(SEED)

TEST_SIZE = 0.4






# ===========================================================================
# TAHAP 1 — FEATURE EXTRACTION
# ===========================================================================

def extract_features(trace):
    """
    Ekstrak 11 fitur temporal-spektral sesuai definisi penelitian.

    Urutan fitur:
      Temporal (6):
        Mean, Standard_Deviation, Maximum_Amplitude, Kurtosis,
        Skewness, Zero_Crossing_Rate.
      Spektral (5):
        Dominant_Frequency, Spectral_Entropy, RMS_Bandwidth,
        Spectral_Centroid, Spectral_Energy.

    Catatan:
      - Kurtosis menggunakan excess kurtosis (Fisher).
      - Spectral_Entropy dinormalisasi ke rentang 0–1.
      - Spectral_Centroid dan RMS_Bandwidth menggunakan bobot power.
      - Spectral_Energy dihitung dari spektrum satu sisi dengan Parseval,
        sehingga ekuivalen dengan sum(data**2) pada domain waktu.
    """
    data = np.asarray(trace.data, dtype=float)
    fs = float(trace.stats.sampling_rate)

    if data.size < 10 or not np.all(np.isfinite(data)) or fs <= 0:
        return [np.nan] * 11

    # ---------------------------------------------------------------
    # A. FITUR TEMPORAL
    # ---------------------------------------------------------------
    mean_value = float(np.mean(data))
    standard_deviation = float(np.std(data, ddof=0))
    maximum_amplitude = float(np.max(np.abs(data)))

    # Excess kurtosis (Fisher): Gaussian distribution has value near 0.
    kurt = float(kurtosis(data, fisher=True, bias=False))
    skewness = float(skew(data, bias=False))

    # Zero-crossing rate = number of sign transitions / (N - 1).
    zero_crossing_rate = float(
        np.count_nonzero(np.diff(np.signbit(data))) / (data.size - 1)
    )

    # ---------------------------------------------------------------
    # B. FITUR SPEKTRAL
    # ---------------------------------------------------------------
    n = data.size
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(data))
    power = spectrum ** 2
    total_power = float(np.sum(power))

    if power.size == 0 or not np.isfinite(total_power) or total_power <= 0:
        dominant_frequency = 0.0
        spectral_entropy = 0.0
        rms_bandwidth = 0.0
        spectral_centroid = 0.0
        spectral_energy = 0.0
    else:
        # Dominant frequency: frequency bin with maximum spectral power.
        dominant_frequency = float(freqs[int(np.argmax(power))])

        # Normalized power distribution for entropy and spectral moments.
        p = power / total_power
        nonzero_p = p[p > 0]

        # Normalized Shannon spectral entropy, bounded between 0 and 1.
        if p.size > 1:
            entropy = -float(np.sum(nonzero_p * np.log2(nonzero_p)))
            spectral_entropy = float(entropy / np.log2(p.size))
        else:
            spectral_entropy = 0.0

        # Power-weighted spectral centroid.
        spectral_centroid = float(np.sum(freqs * p))

        # RMS bandwidth around the power-weighted spectral centroid.
        rms_bandwidth = float(
            np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * p))
        )

        # One-sided spectral energy using Parseval's theorem.
        # Interior positive-frequency bins are doubled; DC and Nyquist
        # (when present) are not doubled.
        one_sided_weights = np.ones_like(power)
        if n % 2 == 0:          # even N: last bin is Nyquist
            if power.size > 2:
                one_sided_weights[1:-1] = 2.0
        else:                   # odd N: no exact Nyquist bin
            if power.size > 1:
                one_sided_weights[1:] = 2.0
        spectral_energy = float(np.sum(one_sided_weights * power) / n)

    return [
        mean_value,
        standard_deviation,
        maximum_amplitude,
        kurt,
        skewness,
        zero_crossing_rate,
        dominant_frequency,
        spectral_entropy,
        rms_bandwidth,
        spectral_centroid,
        spectral_energy,
    ]

def _prepare_array_traces(stream, station_coords):
    """
    Menyiapkan satu trace per stasiun dengan komponen yang sama dan waktu
    tumpang-tindih. Koordinat lokal dikonversi ke kilometer:
    x positif ke timur, y positif ke utara.
    """
    # Pilih satu trace per stasiun; jika ada beberapa komponen, utamakan
    # komponen yang sama dengan trace valid pertama (misalnya EHZ).
    candidates = []
    for tr in stream:
        sta = str(tr.stats.station)
        if sta not in station_coords or len(tr.data) < 10:
            continue
        if not np.all(np.isfinite(np.asarray(tr.data, dtype=float))):
            continue
        candidates.append(tr.copy())

    if not candidates:
        return [], [], np.nan, []

    reference_channel = candidates[0].stats.channel[-1:] if candidates[0].stats.channel else ""
    if reference_channel:
        same_component = [
            tr for tr in candidates
            if tr.stats.channel and tr.stats.channel[-1:] == reference_channel
        ]
        if len(same_component) >= 3:
            candidates = same_component

    # Deduplicate station codes, choosing the longest available trace.
    by_station = {}
    for tr in candidates:
        sta = str(tr.stats.station)
        if sta not in by_station or tr.stats.npts > by_station[sta].stats.npts:
            by_station[sta] = tr

    # Stable station ordering makes the result reproducible.
    ordered_stations = [sta for sta in station_coords if sta in by_station]
    traces = [by_station[sta] for sta in ordered_stations]
    if len(traces) < 3:
        return [], [], np.nan, []

    fs = float(traces[0].stats.sampling_rate)
    if not np.isfinite(fs) or fs <= 0:
        return [], [], np.nan, []

    # Bring traces to the same sampling rate before comparing time delays.
    for tr in traces:
        if not np.isclose(float(tr.stats.sampling_rate), fs, rtol=0, atol=1e-6):
            tr.resample(fs)

    # Restrict analysis to the actual time intersection shared by all stations.
    common_start = max(tr.stats.starttime for tr in traces)
    common_end = min(tr.stats.endtime for tr in traces)
    if common_end <= common_start:
        return [], [], np.nan, []

    for tr in traces:
        tr.trim(starttime=common_start, endtime=common_end, pad=False, nearest_sample=True)

    min_len = min(int(tr.stats.npts) for tr in traces)
    if min_len < max(20, int(fs * 0.1)):
        return [], [], np.nan, []

    data = []
    for tr in traces:
        x = np.asarray(tr.data[:min_len], dtype=float)
        x = x - np.mean(x)
        if not np.all(np.isfinite(x)) or np.std(x) <= np.finfo(float).eps:
            return [], [], np.nan, []
        data.append(x)

    data = np.asarray(data, dtype=float)

    # Local tangent-plane approximation; adequate for this small Merapi array.
    lats = np.asarray([station_coords[sta][0] for sta in ordered_stations], dtype=float)
    lons = np.asarray([station_coords[sta][1] for sta in ordered_stations], dtype=float)
    lat0_rad = np.deg2rad(float(np.mean(lats)))
    lon0 = float(np.mean(lons))
    lat0 = float(np.mean(lats))
    x_east_km = (lons - lon0) * 111.320 * np.cos(lat0_rad)
    y_north_km = (lats - lat0) * 110.574
    coords_xy = np.column_stack((x_east_km, y_north_km))

    return data, coords_xy, fs, ordered_stations


def _estimate_relative_delays(data, fs, max_lag_seconds=2.0):
    """
    Estimasi delay relatif terhadap trace referensi.
    Konvensi: delay positif berarti trace stasiun tersebut terlambat terhadap
    referensi. Korelasi dihitung sebagai correlate(target, reference).
    """
    n_stations, n_samples = data.shape
    delays = np.zeros(n_stations, dtype=float)
    ref = data[0] - np.mean(data[0])
    max_lag = max(1, min(int(round(max_lag_seconds * fs)), n_samples // 3))

    for i in range(1, n_stations):
        target = data[i] - np.mean(data[i])
        corr = scipy_correlate(target, ref, mode="full", method="fft")
        lags = correlation_lags(len(target), len(ref), mode="full")
        allowed = (lags >= -max_lag) & (lags <= max_lag)
        if not np.any(allowed):
            return None
        corr_allowed = corr[allowed]
        lag_allowed = lags[allowed]
        # Absolute peak tolerates a possible polarity reversal between sensors.
        peak_idx = int(np.argmax(np.abs(corr_allowed)))
        delays[i] = float(lag_allowed[peak_idx]) / fs

    return delays


def _relative_beam_power_for_steering(data, coords_xy, fs, back_azimuth, slowness):
    """Hitung daya beam relatif untuk satu kandidat BAZ/slowness."""
    if (not np.isfinite(back_azimuth) or not np.isfinite(slowness)
            or slowness < 0 or len(data) < 3):
        return np.nan

    # Batasi laju sampel untuk pencarian agar grid search tetap praktis pada
    # ratusan event. resample_poly menerapkan anti-aliasing sebelum decimation.
    if fs > 40.0:
        down = int(np.ceil(fs / 40.0))
        data = resample_poly(data, up=1, down=down, axis=1)
        fs = fs / down

    baz_rad = np.deg2rad(float(back_azimuth))
    # BAZ diukur dari utara searah jarum jam, menuju sumber.
    # Gradien waktu rambat (arah propagasi) adalah kebalikan arah BAZ.
    sx = -float(slowness) * np.sin(baz_rad)  # s/km ke timur
    sy = -float(slowness) * np.cos(baz_rad)  # s/km ke utara
    xy_relative = coords_xy - np.mean(coords_xy, axis=0)
    predicted_delays = xy_relative[:, 0] * sx + xy_relative[:, 1] * sy

    n_stations, n_samples = data.shape
    sample_axis = np.arange(n_samples, dtype=float)
    aligned = np.empty((n_stations, n_samples), dtype=float)
    for i, delay in enumerate(predicted_delays):
        # Jika arrival station terlambat sebesar delay, gunakan x(t + delay)
        # untuk menyelaraskan fase dengan beam.
        aligned[i] = np.interp(
            sample_axis + delay * fs, sample_axis, data[i],
            left=np.nan, right=np.nan
        )

    valid = np.all(np.isfinite(aligned), axis=0)
    if np.count_nonzero(valid) < max(20, int(fs * 0.1)):
        return np.nan
    aligned_valid = aligned[:, valid]
    beam = np.mean(aligned_valid, axis=0)
    beam_energy = float(np.mean(beam ** 2))
    input_energy = float(np.mean(aligned_valid ** 2))
    if not np.isfinite(input_energy) or input_energy <= np.finfo(float).eps:
        return np.nan
    return float(np.clip(beam_energy / input_energy, 0.0, 1.0))


def fk_analysis(stream, station_coords, max_lag_seconds=2.0):
    """Estimasi slowness horizontal dan back-azimuth dari delay antarestasiun.

    Rumus yang digunakan:
        dt_i = sx * (x_i - x_ref) + sy * (y_i - y_ref)
        s_h  = sqrt(sx**2 + sy**2)
        BAZ  = (degrees(atan2(-sx, -sy)) + 360) % 360

    x adalah koordinat timur (km), y koordinat utara (km), delay dalam detik,
    sehingga sx dan sy bersatuan s/km. BAZ diukur dari utara searah jarum jam
    menuju sumber. Tanda dan konvensi arah perlu diverifikasi dengan sinyal
    sintetis yang arah sumbernya diketahui.

    Catatan: estimasi delay menggunakan korelasi silang terhadap trace referensi,
    lalu menyelesaikan gradien waktu dengan least squares. Fungsi ini menggantikan
    grid search lama; alur pipeline dan nama fitur tidak diubah.
    """
    data, coords_xy, fs, stations = _prepare_array_traces(stream, station_coords)

    if len(stations) < 3 or not np.isfinite(fs) or fs <= 0:
        return np.nan, np.nan

    # Array harus memiliki geometri 2-D, bukan hampir segaris.
    centered = coords_xy - np.mean(coords_xy, axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-6) < 2:
        return np.nan, np.nan

    # Estimasi delay relatif terhadap stasiun referensi pertama.
    delays = _estimate_relative_delays(
        data, fs, max_lag_seconds=max_lag_seconds
    )
    if delays is None or len(delays) != len(stations):
        return np.nan, np.nan
    if not np.all(np.isfinite(delays)):
        return np.nan, np.nan

    # Model plane-wave: delay_i - delay_ref = sx*dx + sy*dy.
    # Referensi koordinat dibuat relatif terhadap stasiun pertama.
    xy_rel = coords_xy - coords_xy[0]
    design = xy_rel[1:, :]
    observed_delays = np.asarray(delays[1:], dtype=float)

    if design.shape[0] < 2 or np.linalg.matrix_rank(design, tol=1e-8) < 2:
        return np.nan, np.nan

    try:
        slowness_components, _, _, _ = np.linalg.lstsq(
            design, observed_delays, rcond=None
        )
    except np.linalg.LinAlgError:
        return np.nan, np.nan

    sx = float(slowness_components[0])  # s/km ke arah timur
    sy = float(slowness_components[1])  # s/km ke arah utara
    if not np.isfinite(sx) or not np.isfinite(sy):
        return np.nan, np.nan

    # Apparent horizontal slowness, bukan otomatis slowness 3-D.
    slowness = float(np.hypot(sx, sy))
    back_azimuth = float(
        (np.degrees(np.arctan2(-sx, -sy)) + 360.0) % 360.0
    )

    if not np.isfinite(slowness) or not np.isfinite(back_azimuth):
        return np.nan, np.nan

    return back_azimuth, slowness

def beamforming(stream, station_coords, back_azimuth, slowness):
    """Daya beam relatif delay-and-sum pada BAZ/slowness hasil estimasi.

    Nilai tanpa satuan, yaitu mean(beam**2) / mean(input**2), dibatasi 0..1.
    Ini adalah ukuran koherensi/daya beam relatif, bukan daya absolut.
    Untuk konsistensi, fungsi menggunakan stasiun, komponen, overlap waktu,
    koordinat, dan konvensi steering yang sama dengan fk_analysis().
    """
    if (not np.isfinite(back_azimuth) or not np.isfinite(slowness)
            or slowness < 0):
        return np.nan
    data, coords_xy, fs, stations = _prepare_array_traces(stream, station_coords)
    if len(stations) < 3:
        return np.nan
    centered = coords_xy - np.mean(coords_xy, axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-6) < 2:
        return np.nan
    # Normalisasi per trace membuat ukuran daya relatif tidak didominasi
    # stasiun dengan gain/amplitudo yang paling besar.
    stds = np.std(data, axis=1)
    if np.any(~np.isfinite(stds)) or np.any(stds <= np.finfo(float).eps):
        return np.nan
    data_norm = data / stds[:, None]
    return _relative_beam_power_for_steering(
        data_norm, coords_xy, fs, back_azimuth, slowness
    )


def extract_features_from_trace(trace):
    """Wrapper ekstraksi 11 fitur temporal-spektral yang konsisten."""
    return extract_features(trace)


def preprocess_stream_for_features(
    st_raw,
    target_fs=None,
    fmin=None,
    fmax=None,
):
    """
    Preprocessing lengkap stream seismik sebelum ekstraksi fitur.
    Urutan: merge → detrend → interpolasi → taper → resample.
    Bandpass filter tidak dilakukan karena input diasumsikan sudah difilter 1–20 Hz.

    Digunakan KONSISTEN di training DAN prediksi agar fitur kompatibel.

    Parameter
    ---------
    st_raw     : obspy.Stream  — Stream mentah hasil read().
    paz        : AttribDict    — Pole-zero instrument response.
    prefilter  : list[float]   — Pre-filter untuk instrument correction
                                 [f1, f2, f3, f4] Hz cosine taper.
    target_fs  : float         — Target sampling rate (Hz).
    fmin       : float         — Frekuensi bawah bandpass (Hz).
    fmax       : float         — Frekuensi atas bandpass (Hz).

    Return
    ------
    obspy.Stream — Stream yang sudah diproses, siap untuk ekstraksi fitur.
    """
    if paz       is None: paz       = _DEFAULT_PAZ
    if prefilter is None: prefilter = _PREFILTER
    if target_fs is None: target_fs = _TARGET_FS
    if fmin      is None: fmin      = _FMIN
    if fmax      is None: fmax      = _FMAX

    st = st_raw.copy()

    # ── STEP 1: Merge gap ────────────────────────────────────────────
    st.merge(fill_value=0)

    st_out = Stream()
    for tr in st:
        try:
            # ── STEP 2: Detrend ──────────────────────────────────────
            tr.detrend("demean")
            tr.detrend("linear")

            # ── STEP 3: Interpolasi NaN / masked data ────────────────
            data = tr.data.astype(np.float64)
            if np.ma.is_masked(data):
                data = data.filled(np.nan)
            nan_mask = np.isnan(data)
            if nan_mask.any():
                idx   = np.arange(len(data))
                valid = idx[~nan_mask]
                if len(valid) >= 2:
                    data = np.interp(idx, valid, data[valid])
                elif len(valid) == 1:
                    data[:] = data[valid[0]]
                else:
                    continue   # semua NaN, skip trace
            tr.data = data.astype(np.float32)

            # ── STEP 4: Taper ────────────────────────────────────────
            tr.taper(max_percentage=0.05, type="cosine")

            # ── STEP 6: Resample ke target_fs ────────────────────────
            if tr.stats.sampling_rate != target_fs:
                tr.resample(target_fs)

            # ── STEP 7: Filter bandpass TIDAK dilakukan ─────────────
            # Input diasumsikan sudah difilter 1–20 Hz pada tahap dataset.
            # Jangan filter ulang agar preprocessing konsisten dengan data_training.
            st_out += tr

        except Exception as e:
            print(f"   [WARN] Preprocess gagal {tr.stats.station}"
                  f".{tr.stats.channel}: {e}")
            continue

    return st_out

def preprocess_stream_per_event(
        st_raw,
        target_fs=None,
        fmin=None,
        fmax=None,
    ):
    """
    Preprocessing untuk data yang SUDAH dipotong per event.
    
    Perbedaan dari preprocess_stream_for_features():
    - TIDAK detrend agresif (cukup demean saja)
    - Taper lebih pendek (2%) karena sinyal sudah pendek
    - Instrument correction tetap dilakukan
    - Bandpass filter TIDAK dilakukan (input sudah difilter 1–20 Hz)
    - Tidak ada interpolasi panjang (data sudah bersih)
    
    Urutan:
    1. Merge gap (fill_value=0)
    2. Detrend (demean saja)
    3. Taper (cosine 2%)
    4. Instrument correction (PAZ simulate)
    5. Resample ke target_fs
    6. Tidak melakukan bandpass filter ulang
    """
    if paz       is None: paz       = _DEFAULT_PAZ
    if prefilter is None: prefilter = _PREFILTER
    if target_fs is None: target_fs = _TARGET_FS
    if fmin      is None: fmin      = _FMIN
    if fmax      is None: fmax      = _FMAX

    st = st_raw.copy()
    st.merge(fill_value=0)

    st_out = Stream()
    for tr in st:
        try:
            # STEP 1: Detrend ringan (demean saja)
            # tr.detrend("demean")

            # STEP 2: Taper pendek (2% — data sudah pendek per event)
            tr.taper(max_percentage=0.02, type="cosine")

            # STEP 4: Resample ke target_fs
            # if tr.stats.sampling_rate != target_fs:
            #     tr.resample(target_fs)

            # STEP 5: Bandpass filter
            # nyq       = tr.stats.sampling_rate / 2.0
            # safe_fmax = min(fmax, nyq * 0.9)
            # tr.filter(
            #     "bandpass",
            #     freqmin=fmin,
            #     freqmax=safe_fmax,
            #     corners=4,
            #     zerophase=True,
            # )

            st_out += tr

        except Exception as e:
            print(f"   [WARN] Preprocess gagal {tr.stats.station}"
                  f".{tr.stats.channel}: {e}")
            continue

    return st_out

def run_feature_extraction(data_dir, output_csv, station_coords, valid_labels=None):
    """
    Pipeline lengkap ekstraksi fitur dari seluruh file MiniSEED (.mseed).
    Menghasilkan satu baris per event dengan tepat 14 fitur: 11 temporal-spektral
    (rata-rata antartrace/stasiun) dan 3 spasial dari array.

    Untuk setiap event (sekelompok file .mseed dari stasiun berbeda dengan
    event_id yang sama), fungsi ini:
      1. Membaca semua trace ke dalam satu ObsPy Stream.
      2. Menjalankan FK Analysis → back-azimuth & slowness (event-level).
      3. Menghitung Beam Power (beamforming) (event-level).
      4. Mengekstrak 11 fitur temporal-spektral per trace.
      5. Merata-ratakan 11 fitur tersebut antartrace/stasiun untuk tiap event.
      6. Menambahkan 3 fitur spasial array: Back_Azimuth, Slowness, Beam_Power
         sehingga setiap event memiliki tepat 14 fitur input klasifikasi.
      7. Menyimpan hasil ke file CSV.

    Parameter
    ---------
    data_dir       : str
        Path folder yang berisi subfolder berlabel (misal: Multiphase/, VTB/).
    output_csv     : str
        Path file CSV output untuk menyimpan hasil ekstraksi.
    station_coords : dict
        Dictionary {kode_stasiun: (lat, lon)}.
    valid_labels   : list[str] | None
        Daftar nama label valid (nama subfolder). Default: VALID_LABELS.

    Return
    ------
    pd.DataFrame
        DataFrame berisi semua fitur yang diekstrak (satu baris per event).
    """
    if valid_labels is None:
        valid_labels = VALID_LABELS

    print("=" * 60)
    print("TAHAP 1: EKSTRAKSI FITUR (EVENT-LEVEL)")
    print("=" * 60)
    print(f"  Folder data    : {data_dir}")
    print(f"  Output CSV     : {output_csv}")
    print(f"  Label valid    : {valid_labels}")
    print()

    # Normalisasi nama folder kelas agar variasi penulisan umum diterima.
    # Label internal tetap konsisten: Regional_Earthquake, Multiphase, VTB, Rockfall.
    def _norm_label(name):
        return "".join(ch.lower() for ch in str(name) if ch.isalnum())

    aliases = {
        _norm_label("Multiphase"): "Multiphase",
        _norm_label("MP"): "Multiphase",
        _norm_label("VTB"): "VTB",
        _norm_label("Rockfall"): "Rockfall",
        _norm_label("Regional_Earthquake"): "Regional_Earthquake",
        _norm_label("Regional Earthquake"): "Regional_Earthquake",
        _norm_label("Regional-Earthquake"): "Regional_Earthquake",
        _norm_label("Gempa Bumi"): "Regional_Earthquake",
        _norm_label("Gempa Bumi NEV"): "Regional_Earthquake",
        _norm_label("NEV"): "Regional_Earthquake",
    }
    allowed_labels = set(valid_labels)
    labeled_event_groups = defaultdict(lambda: defaultdict(list))
    for root, dirs, files in os.walk(data_dir):
        folder_name = os.path.basename(root)
        canonical_label = aliases.get(_norm_label(folder_name))
        if canonical_label is None or canonical_label not in allowed_labels:
            continue
        for file in files:
            if file.lower().endswith((".mseed", ".miniseed", ".msd")):
                # Nama file diasumsikan berakhir dengan kode stasiun, misalnya
                # 20230826_221140-221310_RE5DE.mseed. Semua stasiun untuk event
                # yang sama dikelompokkan menjadi satu baris/event.
                stem = os.path.splitext(file)[0]
                parts = stem.split("_")
                event_id = "_".join(parts[:-1]) if len(parts) > 1 else stem
                labeled_event_groups[canonical_label][event_id].append(
                    os.path.join(root, file)
                )

    all_features, event_ids, labels = [], [], []
    source_files = []
    
    total_events = sum(len(v) for v in labeled_event_groups.values())
    processed = 0

    base_feature_names = [
        'Mean',
        'Standard_Deviation',
        'Maximum_Amplitude',
        'Kurtosis',
        'Skewness',
        'Zero_Crossing_Rate',
        'Dominant_Frequency',
        'Spectral_Entropy',
        'RMS_Bandwidth',
        'Spectral_Centroid',
        'Spectral_Energy'
    ]

    for label, events_by_id in labeled_event_groups.items():
        for event_id, files in events_by_id.items():
            st = Stream()
            for f in files:
                try:
                    st += read(f)
                except Exception as e:
                    print(f"  [WARN] Gagal baca {os.path.basename(f)}: {e}")

            if len(st) < 3:
                print(f"  [SKIP] {event_id} — hanya {len(st)} trace, butuh minimal 3 untuk FK Analysis.")
                continue

            # Event-level features
            baz, slowness = fk_analysis(st, station_coords)
            beam_power = beamforming(st, station_coords, baz, slowness)

            # Trace-level features
            trace_features_list = [extract_features(tr) for tr in st]

            if not trace_features_list:
                continue

            # Satu event = 11 fitur temporal-spektral dirata-ratakan antarstasiun
            # + 3 fitur spasial array. Total tepat 14 fitur per event.
            features_array = np.asarray(trace_features_list, dtype=float)
            with np.errstate(invalid="ignore"):
                event_temporal_spectral = np.nanmean(features_array, axis=0)
            event_feature_vector = np.concatenate([
                event_temporal_spectral, [baz, slowness, beam_power]
            ])

            all_features.append(event_feature_vector)

            event_ids.append(event_id)

            labels.append(label)

            source_files.append(";".join(files))

            processed += 1
            if processed % 10 == 0 or processed == total_events:
                print(f"  Proses {processed}/{total_events} event...")

    # Define column names for the new event-level dataframe
    event_level_columns = ["Back_Azimuth", "Slowness", "Beam_Power"]
    columns = base_feature_names + event_level_columns
    if len(columns) != 14:
        raise RuntimeError(f"Kesalahan internal: seharusnya 14 fitur, ditemukan {len(columns)}")

    # ==========================================================
    # Membuat DataFrame hasil ekstraksi fitur
    # ==========================================================
    df = pd.DataFrame(all_features, columns=columns)

    df.insert(0, "Event", event_ids)
    df.insert(1, "Source_Files", source_files)
    df.insert(2, "Label", labels)

    os.makedirs(
        os.path.dirname(os.path.abspath(output_csv)),
        exist_ok=True
    )

    # ==========================================================
    # Simpan CSV
    # ==========================================================
    df.to_csv(output_csv, index=False)

    print()
    print(f"  Total event (baris): {len(df)}")
    print(f"  Total fitur per event: {len(columns)} (target: 14 = 11 temporal-spektral + 3 spasial)")
    print("  Distribusi kelas:")
    print(df["Label"].value_counts().to_string(header=False))
    print(f"✅ CSV disimpan: {output_csv}")

    # ==========================================================
    # Simpan TXT
    # ==========================================================
    txt_file = output_csv.replace(".csv", ".txt")

    with open(txt_file, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("EVENT FEATURE EXTRACTION\n")
        f.write("=" * 60 + "\n\n")

        for _, row in df.iterrows():

            f.write(f"Event : {row['Event']}\n")
            f.write(f"Label : {row['Label']}\n\n")

            f.write("Source Files:\n")

            for src in row["Source_Files"].split(";"):
                f.write(f"   {os.path.basename(src)}\n")

            f.write("\n")

            for col in df.columns:

                if col in ["Event", "Label", "Source_Files"]:
                    continue

                f.write(f"{col:30s}: {row[col]}\n")

            f.write("\n")
            f.write("=" * 60 + "\n\n")

    # ==========================================================
    # Simpan gambar waveform
    # ==========================================================
    wave_folder = os.path.join(
        os.path.dirname(output_csv),
        "Feature_Waveforms"
    )

    save_feature_waveforms(
        df,
        wave_folder
    )

    print(f"✅ TXT disimpan : {txt_file}")
    print(f"✅ PNG disimpan : {wave_folder}")

    return df
def save_feature_waveforms(df, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    for _, row in df.iterrows():

        try:

            files = row["Source_Files"].split(";")

            st = Stream()

            for f in files:
                st += read(f)

            plt.figure(figsize=(12,4))

            for tr in st:

                t = np.arange(tr.stats.npts)/tr.stats.sampling_rate

                plt.plot(
                    t,
                    tr.data,
                    linewidth=0.7,
                    alpha=0.8,
                    label=tr.stats.station
                )

            plt.title(
                f'{row["Event"]} ({row["Label"]})'
            )

            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")

            plt.legend(fontsize=8)

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    output_folder,
                    row["Event"] + ".png"
                ),
                dpi=150
            )

            plt.close()

        except Exception as e:

            print(f"Gagal : {row['Event']} -> {e}")

# ===========================================================================
# PREPROCESSING PIPELINE UNTUK DATA PREDIKSI
# ===========================================================================

# PAZ (Poles and Zeros) default instrumen RSAM/seismometer Merapi
# Sesuaikan nilai ini dengan spesifikasi instrumen yang digunakan

_TARGET_FS  = 100.0                     # Hz
_FMIN       = 1.0                       # Hz  — sesuaikan jika perlu
_FMAX       = 20.0                      # Hz


def run_feature_extraction_predict(
        data_dir, output_csv, station_coords,
        already_cut=False,
    ):
    """
    MODIFIED: Aggregates features at the event level for prediction data.
    """
    print("=" * 60)
    print("EKSTRAKSI FITUR PREDIKSI (EVENT-LEVEL)")
    print("=" * 60)
    print(f"  Folder data  : {data_dir}")
    print(f"  Output CSV   : {output_csv}")
    print(f"  Mode         : {'Per-Event (already cut)' if already_cut else 'Daily SEED'}")
    print()

    all_files = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".mseed") or (
                "." in f and not f.endswith(".csv") and not f.endswith(".txt")
            ):
                all_files.append(os.path.join(root, f))

    if not all_files:
        print(f"  [ERROR] Tidak ada file .mseed di: {data_dir}")
        return pd.DataFrame()

    print(f"  Total file ditemukan: {len(all_files)}")

    event_groups = defaultdict(list)
    for filepath in all_files:
        fname = os.path.basename(filepath)
        parts_underscore = fname.split("_")
        parts_dot = fname.replace(".mseed", "").split(".")
        if already_cut:
            if (len(parts_underscore) >= 4 and len(parts_underscore[0]) == 8 and parts_underscore[0].isdigit()):
                event_id = "_".join(parts_underscore[:3])
            elif len(parts_dot) >= 7:
                event_id = f"{parts_dot[-2]}.{parts_dot[-1]}"
            else:
                event_id = fname.replace(".mseed", "")
        else:
            if (len(parts_underscore) >= 3 and len(parts_underscore[0]) == 8):
                event_id = "_".join(parts_underscore[:3])
            elif len(parts_dot) >= 7:
                event_id = f"{parts_dot[-2]}.{parts_dot[-1]}"
            elif len(parts_dot) >= 2:
                event_id = f"{parts_dot[-2]}.{parts_dot[-1]}"
            else:
                event_id = fname
        event_groups[event_id].append(filepath)

    print(f"  Total event (grup) : {len(event_groups)}")
    print()

    all_features, event_names, prediction_sources = [], [], []
    total = len(event_groups)
    processed = 0
    preproc_fn = preprocess_stream_per_event if already_cut else preprocess_stream_for_features
    
    base_feature_names = [
        'Mean',
        'Standard_Deviation',
        'Maximum_Amplitude',
        'Kurtosis',
        'Skewness',
        'Zero_Crossing_Rate',
        'Dominant_Frequency',
        'Spectral_Entropy',
        'RMS_Bandwidth',
        'Spectral_Centroid',
        'Spectral_Energy'
    ]

    for event_id, files in event_groups.items():
        st = Stream()
        for f in files:
            try:
                st += read(f)
            except Exception as e:
                print(f"   [WARN] Gagal baca {os.path.basename(f)}: {e}")

        if len(st) == 0:
            continue

        st = preproc_fn(st)
        if len(st) == 0:
            print(f"   [WARN] {event_id}: semua trace gagal preprocessing")
            continue

        baz, slowness = fk_analysis(st, station_coords) if len(st) >= 3 else (np.nan, np.nan)
        beam_power = beamforming(st, station_coords, baz, slowness)

        trace_features_list = [extract_features_from_trace(tr) for tr in st]
        if not trace_features_list:
            continue

        # Rata-rata 11 fitur temporal-spektral antartrace/stasiun;
        # gabungkan dengan 3 fitur spasial agar totalnya tepat 14.
        features_array = np.asarray(trace_features_list, dtype=float)
        with np.errstate(invalid="ignore"):
            event_temporal_spectral = np.nanmean(features_array, axis=0)
        event_feature_vector = np.concatenate([
            event_temporal_spectral, [baz, slowness, beam_power]
        ])

        all_features.append(event_feature_vector)
        event_names.append(event_id)
        prediction_sources.append(";".join(files))

        processed += 1
        if processed % 10 == 0 or processed == total:
            print(f"  Proses {processed}/{total} event...")

    if not all_features:
        print("  [ERROR] Tidak ada fitur yang berhasil diekstrak.")
        return pd.DataFrame()

    event_level_columns = ["Back_Azimuth", "Slowness", "Beam_Power"]
    columns = base_feature_names + event_level_columns
    if len(columns) != 14:
        raise RuntimeError(f"Kesalahan internal: seharusnya 14 fitur, ditemukan {len(columns)}")

    # ==========================================================
    # Membuat DataFrame hasil ekstraksi fitur
    # ==========================================================
    df = pd.DataFrame(all_features, columns=columns)

    df.insert(0, "Event", event_names)
    df.insert(1, "Source_Files", prediction_sources)
    df.insert(2, "Label", "Unknown")

    # ==========================================================
    # Simpan CSV
    # ==========================================================
    os.makedirs(
        os.path.dirname(os.path.abspath(output_csv)),
        exist_ok=True
    )

    df.to_csv(output_csv, index=False)

    # ==========================================================
    # Simpan TXT
    # ==========================================================
    txt_file = output_csv.replace(".csv", ".txt")

    with open(txt_file, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("EVENT FEATURE EXTRACTION\n")
        f.write("=" * 60 + "\n\n")

        for _, row in df.iterrows():

            f.write(f"Event : {row['Event']}\n")
            f.write(f"Label : {row['Label']}\n\n")

            f.write("Source Files:\n")

            for src in row["Source_Files"].split(";"):
                f.write(f"   {os.path.basename(src)}\n")

            f.write("\n")

            for col in df.columns:

                if col in ["Event", "Label", "Source_Files"]:
                    continue

                f.write(f"{col:30s}: {row[col]}\n")

            f.write("\n")
            f.write("=" * 60 + "\n\n")

    # ==========================================================
    # Simpan gambar waveform
    # ==========================================================
    wave_folder = os.path.join(
        os.path.dirname(output_csv),
        "Feature_Waveforms"
    )

    save_feature_waveforms(
        df,
        wave_folder
    )

    print()
    print(f"  Total event (baris): {len(df)}")
    print(f"  Total fitur per event: {len(columns)} (target: 14 = 11 temporal-spektral + 3 spasial)")
    print(df["Label"].value_counts().to_string(header=False))
    print(f"✅ CSV disimpan: {output_csv}")
    print(f"✅ TXT disimpan: {txt_file}")
    print(f"✅ Waveform disimpan: {wave_folder}")

    return df

# ===========================================================================
# TAHAP 2 — MODEL TRAINING (SVM + XGBoost + SMOTE + GridSearchCV)
# ===========================================================================

def build_pipelines(n_classes):
    """
    Membuat dua pipeline ML yang siap dilatih: SVM-RBF dan XGBoost.

    Setiap pipeline terdiri dari langkah-langkah berurutan:
      SVM  : StandardScaler → SMOTE → SVC(kernel=rbf)
      XGB  : StandardScaler → SMOTE → XGBClassifier

    Mengapa pipeline?
    -----------------
    Pipeline memastikan bahwa setiap langkah preprocessing (SMOTE, scaling)
    hanya diterapkan pada data training di dalam setiap fold cross-validation,
    sehingga mencegah data leakage.

    Parameter
    ---------
    n_classes : int
        Jumlah kelas unik dalam dataset (untuk konfigurasi XGBoost).

    Return
    ------
    tuple (svm_pipe, xgb_pipe, svm_grid, xgb_grid)
        Pipeline dan hyperparameter grid untuk GridSearchCV.

    Catatan SMOTE
    -------------
    SMOTE (Synthetic Minority Over-sampling Technique) menghasilkan sampel
    sintetis dari kelas minoritas dengan interpolasi di ruang fitur antar
    tetangga terdekat. Ini lebih baik dari random oversampling karena
    menambah keragaman data.

    Hyperparameter yang Di-tune
    ---------------------------
    SVM  : C (regularisasi) dan gamma (lebar kernel RBF).
           C tinggi = margin ketat (rentan overfitting).
           gamma kecil = radius kernel luas (lebih general).
    XGB  : n_estimators, max_depth, learning_rate, subsample, colsample_bytree.
    """
    svm_pipe = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote",  SMOTE(random_state=42)),
        ("model",  SVC(
            kernel="rbf", probability=True,
            class_weight="balanced", random_state=42
        )),
    ])

    # Scaling dipakai sebelum SMOTE agar pencarian tetangga SMOTE tidak
    # didominasi fitur yang memiliki rentang numerik paling besar. XGBoost
    # sendiri tidak mensyaratkan scaling, tetapi transformasi ini konsisten
    # dan berada di dalam pipeline sehingga hanya di-fit pada training fold.
    xgb_pipe = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("model", XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=42,
            tree_method="hist",
            n_jobs=-1,
        )),
    ])

    svm_grid = {
        "model__C":     [0.1, 1, 10],
        "model__gamma": ["scale", "auto"],
    }

    xgb_grid = {
        "model__n_estimators":     [50, 100,150],
        "model__max_depth":        [2, 3],
        "model__learning_rate":    [0.03, 0.05],
        "model__subsample":        [0.6, 0.8],
        "model__colsample_bytree": [0.6, 0.8],
        "model__min_child_weight": [3,5,7],
        "model__gamma"           : [0.5,1,2],
        "model__reg_alpha"       : [0,0.5,1],
        "model__reg_lambda"      : [2,5,10]
    }

    return svm_pipe, xgb_pipe, svm_grid, xgb_grid

def bootstrap_metric_ci(y_true, y_pred, metric_fn, n_bootstrap=2000, random_state=42):
    """Percentile 95% bootstrap CI for a metric on held-out predictions.

    Resamples test-event indices with replacement. This quantifies uncertainty
    conditional on the particular fitted model and holdout split; it does not
    replace repeated train/test splits or cross-validation.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        return (np.nan, np.nan)
    rng = np.random.RandomState(random_state)
    values = []
    # Stratified bootstrap: resample within each true class, preserving each
    # class's observed support. This is particularly important for balanced
    # accuracy when the held-out test set is small (e.g. split 90:10).
    class_indices = [np.flatnonzero(y_true == cls) for cls in np.unique(y_true)]
    for _ in range(int(n_bootstrap)):
        sampled_parts = [
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices if len(indices) > 0
        ]
        idx = np.concatenate(sampled_parts) if sampled_parts else np.array([], dtype=int)
        try:
            value = metric_fn(y_true[idx], y_pred[idx])
            if np.isfinite(value):
                values.append(float(value))
        except (ValueError, ZeroDivisionError):
            continue
    if not values:
        return (np.nan, np.nan)
    return tuple(np.percentile(values, [2.5, 97.5]).tolist())


def evaluate_statistics(y_test, y_pred, class_names, model_name):
    """Print holdout metrics and bootstrap 95% CI for key aggregate metrics."""
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weight_p, weight_r, weight_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    ci_acc = bootstrap_metric_ci(y_test, y_pred, accuracy_score)
    ci_bal = bootstrap_metric_ci(y_test, y_pred, balanced_accuracy_score, random_state=43)
    ci_f1 = bootstrap_metric_ci(
        y_test, y_pred,
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        random_state=44,
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)
    print(f"Accuracy            : {acc:.4f} (95% CI: {ci_acc[0]:.4f}–{ci_acc[1]:.4f})")
    print(f"Balanced Accuracy   : {bal_acc:.4f} (95% CI: {ci_bal[0]:.4f}–{ci_bal[1]:.4f})")
    print(f"Macro Precision     : {macro_p:.4f}")
    print(f"Macro Recall        : {macro_r:.4f}")
    print(f"Macro F1            : {macro_f1:.4f} (95% CI: {ci_f1[0]:.4f}–{ci_f1[1]:.4f})")
    print(f"Weighted Precision  : {weight_p:.4f}")
    print(f"Weighted Recall     : {weight_r:.4f}")
    print(f"Weighted F1         : {weight_f1:.4f}")
    print("=" * 60)
    return {
        "Accuracy": acc, "Accuracy_CI_Lower": ci_acc[0], "Accuracy_CI_Upper": ci_acc[1],
        "Balanced_Accuracy": bal_acc, "Balanced_Accuracy_CI_Lower": ci_bal[0],
        "Balanced_Accuracy_CI_Upper": ci_bal[1], "Precision_macro": macro_p,
        "Recall_macro": macro_r, "F1-macro": macro_f1,
        "F1_macro_CI_Lower": ci_f1[0], "F1_macro_CI_Upper": ci_f1[1],
        "F1_weighted": weight_f1,
    }

def run_training(output_csv, model_output, test_size=TEST_SIZE, random_state=42):
    """Train SVM-RBF and XGBoost with stratified holdout + training-only tuning.

    The test set is held out before tuning. GridSearchCV, scaling and SMOTE
    operate only inside folds of the training subset. The saved test set is
    used once for final holdout evaluation.
    """
    print("\n" + "=" * 68)
    print("TAHAP 2: TRAINING + HYPERPARAMETER TUNING (EVENT-LEVEL)")
    print("=" * 68)
    print(f"Input CSV    : {output_csv}")
    print(f"Output model : {model_output}")
    print(f"Test size    : {test_size:.0%}")

    if not 0 < test_size < 1:
        raise ValueError("test_size harus berada di antara 0 dan 1.")
    if not os.path.isfile(output_csv):
        raise FileNotFoundError(f"CSV fitur tidak ditemukan: {output_csv}")

    # Pastikan folder output ada SEBELUM berkas split ditulis.
    os.makedirs(model_output, exist_ok=True)

    df = pd.read_csv(output_csv)
    required = {"Label", "Event", "Source_Files"}
    missing = required - set(df.columns)
    if df.empty or missing:
        raise ValueError(f"CSV kosong atau kolom wajib hilang: {sorted(missing)}")

    # Gunakan hanya kolom fitur numerik; metadata Event/Source_Files/Label tidak masuk X.
    expected_feature_cols = [
        'Mean',
        'Standard_Deviation',
        'Maximum_Amplitude',
        'Kurtosis',
        'Skewness',
        'Zero_Crossing_Rate',
        'Dominant_Frequency',
        'Spectral_Entropy',
        'RMS_Bandwidth',
        'Spectral_Centroid',
        'Spectral_Energy',
        'Back_Azimuth',
        'Slowness',
        'Beam_Power'
    ]
    missing_features = [c for c in expected_feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(
            "CSV belum memakai skema tepat 14 fitur temporal-spektral + array. "
            f"Kolom yang hilang: {missing_features}. Jalankan ulang mode extract/all "
            "untuk membuat CSV baru sebelum training."
        )
    feature_cols = expected_feature_cols
    extra_numeric = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in expected_feature_cols
    ]
    if extra_numeric:
        print(f"Info: kolom numerik lain tidak dipakai sebagai input model: {extra_numeric}")

    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=feature_cols + ["Label", "Event", "Source_Files"]).copy()
    removed = before - len(df)
    if removed:
        print(f"Peringatan: {removed} baris dihapus karena NaN/Inf pada fitur/metadata.")
    if df.empty:
        raise ValueError("Tidak ada baris valid setelah pemeriksaan NaN/Inf.")

    X = df[feature_cols].astype(float).reset_index(drop=True)
    y_text = df["Label"].astype(str).reset_index(drop=True)
    event_names = df["Event"].astype(str).reset_index(drop=True)
    source_files = df["Source_Files"].astype(str).reset_index(drop=True)

    le = LabelEncoder()
    y_enc = le.fit_transform(y_text)
    class_counts = pd.Series(y_enc).value_counts().sort_index()
    if len(le.classes_) < 2:
        raise ValueError("Dataset harus memiliki minimal dua kelas.")
    if class_counts.min() < 2:
        raise ValueError(
            "Setiap kelas harus memiliki minimal dua sampel agar stratified split dapat dilakukan. "
            f"Jumlah per kelas: {dict(zip(le.classes_, class_counts.tolist()))}"
        )

    print("\nDistribusi kelas keseluruhan:")
    print(y_text.value_counts().reindex(le.classes_, fill_value=0).to_string())
    print("\nMapping kelas:")
    for idx, cls in enumerate(le.classes_):
        print(f"  {idx} -> {cls}")

    # Stratified split; seluruh metadata mengikuti indeks split yang sama.
    X_train, X_test, y_train, y_test, event_train, event_test, source_train, source_test = train_test_split(
        X, y_enc, event_names, source_files,
        test_size=test_size,
        random_state=random_state,
        stratify=y_enc,
    )

    train_labels = le.inverse_transform(np.asarray(y_train, dtype=int))
    test_labels = le.inverse_transform(np.asarray(y_test, dtype=int))
    train_df = X_train.copy()
    train_df.insert(0, "Event", np.asarray(event_train))
    train_df.insert(1, "Source_Files", np.asarray(source_train))
    train_df["Label"] = train_labels

    test_df = X_test.copy()
    test_df.insert(0, "Event", np.asarray(event_test))
    test_df.insert(1, "Source_Files", np.asarray(source_test))
    test_df["Label"] = test_labels

    print(f"\nJumlah event total : {len(df)}")
    print(f"Training set       : {len(X_train)} ({len(X_train)/len(df):.1%})")
    print(f"Testing set        : {len(X_test)} ({len(X_test)/len(df):.1%})")
    print("\nDistribusi kelas TRAINING:")
    print(pd.Series(train_labels).value_counts().reindex(le.classes_, fill_value=0).to_string())
    print("\nDistribusi kelas TESTING:")
    print(pd.Series(test_labels).value_counts().reindex(le.classes_, fill_value=0).to_string())

    train_df.to_csv(os.path.join(model_output, "training_data.csv"), index=False)
    test_df.to_csv(os.path.join(model_output, "testing_data.csv"), index=False)
    with open(os.path.join(model_output, "training_data.txt"), "w", encoding="utf-8") as f:
        f.write("TRAINING DATA\n" + "=" * 50 + "\n")
        for event, label in zip(event_train, train_labels):
            f.write(f"{event}\t{label}\n")
    with open(os.path.join(model_output, "testing_data.txt"), "w", encoding="utf-8") as f:
        f.write("TESTING DATA\n" + "=" * 50 + "\n")
        for event, label in zip(event_test, test_labels):
            f.write(f"{event}\t{label}\n")

    # Simpan visual waveform jika fungsi tersedia; kegagalan visual tidak menghentikan training.
    try:
        save_waveform_images(train_df, os.path.join(model_output, "Training_Waveforms"))
        save_waveform_images(test_df, os.path.join(model_output, "Testing_Waveforms"))
    except Exception as exc:
        print(f"[WARN] Pembuatan gambar waveform dilewati: {exc}")

    # Tentukan jumlah fold berdasarkan jumlah kelas terkecil pada training set.
    train_counts = pd.Series(y_train).value_counts()
    min_train_class = int(train_counts.min())
    n_splits = min(5, min_train_class)
    if n_splits < 2:
        raise ValueError(
            "Jumlah sampel kelas terkecil pada training tidak cukup untuk cross-validation. "
            f"Distribusi: {dict(zip(le.classes_, np.bincount(y_train, minlength=len(le.classes_))))}"
        )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    print(f"\nCross-validation tuning: StratifiedKFold({n_splits}) pada TRAINING saja.")

    svm_pipe, xgb_pipe, svm_grid, xgb_grid = build_pipelines(len(le.classes_))
    svm_search = GridSearchCV(
        estimator=svm_pipe, param_grid=svm_grid,
        scoring="f1_macro", cv=cv, n_jobs=-1, verbose=1,
        refit=True, error_score="raise"
    )
    # Grid penuh XGBoost berisi ribuan kombinasi dan terlalu mahal bila diulang
    # untuk empat skenario split. RandomizedSearchCV mengevaluasi 40 kombinasi
    # yang dipilih reproducibly; semua tuning tetap hanya di training folds.
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=xgb_grid,
        n_iter=min(40, int(np.prod([len(v) for v in xgb_grid.values()]))),
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=random_state,
        refit=True,
        error_score="raise"
    )

    print("\n[1/2] Hyperparameter tuning SVM-RBF...")
    svm_search.fit(X_train, y_train)
    print("\n[2/2] Hyperparameter tuning XGBoost...")
    xgb_search.fit(X_train, y_train)

    svm_cv_mean = float(svm_search.best_score_)
    svm_cv_std = float(svm_search.cv_results_["std_test_score"][svm_search.best_index_])
    xgb_cv_mean = float(xgb_search.best_score_)
    xgb_cv_std = float(xgb_search.cv_results_["std_test_score"][xgb_search.best_index_])

    print("\n===== BEST STRATIFIED CV SCORE (TRAINING ONLY; SCORING F1-MACRO) =====")
    print(f"SVM-RBF : {svm_cv_mean:.4f} +/- {svm_cv_std:.4f}")
    print(f"XGBoost : {xgb_cv_mean:.4f} +/- {xgb_cv_std:.4f}")

    # Final holdout metrics: test set is not used for tuning.
    for name, search in [("SVM-RBF", svm_search), ("XGBoost", xgb_search)]:
        pred = search.predict(X_test)
        print(f"\n{'=' * 60}\n{name} — FINAL HOLDOUT TEST\nBest params: {search.best_params_}")
        evaluate_statistics(y_test, pred, le.classes_, name)
        print(classification_report(
            y_test, pred, labels=np.arange(len(le.classes_)),
            target_names=le.classes_, digits=4, zero_division=0
        ))
        print("Confusion matrix (rows=actual, columns=predicted):")
        print(confusion_matrix(y_test, pred, labels=np.arange(len(le.classes_))))

    model_path = os.path.join(model_output, "seismic_models.joblib")
    joblib.dump({
        "label_encoder": le,
        "feature_cols": feature_cols,
        "svm_best": svm_search.best_estimator_,
        "xgb_best": xgb_search.best_estimator_,
        "svm_best_params": svm_search.best_params_,
        "xgb_best_params": xgb_search.best_params_,
        "svm_cv_mean": svm_cv_mean,
        "svm_cv_std": svm_cv_std,
        "xgb_cv_mean": xgb_cv_mean,
        "xgb_cv_std": xgb_cv_std,
        "cv_n_splits": n_splits,
        "X_train": X_train,
        "y_train": np.asarray(y_train),
        "X_test": X_test,
        "y_test": np.asarray(y_test),
        "event_train": event_train,
        "event_test": event_test,
        "source_train": source_train,
        "source_test": source_test,
        "test_size": test_size,
        "random_state": random_state,
        "n_total": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "class_counts_total": y_text.value_counts().to_dict(),
        "class_counts_train": pd.Series(train_labels).value_counts().to_dict(),
        "class_counts_test": pd.Series(test_labels).value_counts().to_dict(),
    }, model_path)
    print(f"\nModel dan data split disimpan: {model_path}")

    return {
        "svm": svm_search.best_estimator_,
        "xgb": xgb_search.best_estimator_,
    }, le, feature_cols, X_test, y_test, event_test, source_test

# ===========================================================================
# FUNGSI BARU UNTUK MENYIMPAN GAMBAR TRAINING & TESTING
# ===========================================================================

def save_waveform_images(df_split, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    for _, row in df_split.iterrows():

        try:

            files = row["Source_Files"].split(";")

            st = Stream()

            for f in files:
                st += read(f)

            tr = st[0]

            t = np.arange(tr.stats.npts) / tr.stats.sampling_rate

            plt.figure(figsize=(10,3))

            plt.plot(t, tr.data, color="black", linewidth=0.7)

            plt.title(f'{row["Event"]} ({row["Label"]})')

            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    output_folder,
                    row["Event"] + ".png"
                ),
                dpi=150
            )

            plt.close()

        except Exception as e:

            print(f"Gagal membuat gambar {row['Event']} : {e}")
# ===========================================================================
# FIGURE 14
# Waveform + FFT Example
# ===========================================================================

def compute_fft(trace):
    """
    Menghitung FFT satu trace.
    """

    data = trace.data.astype(float)

    fs = trace.stats.sampling_rate

    n = len(data)

    freq = np.fft.rfftfreq(n, d=1/fs)

    amp = np.abs(np.fft.rfft(data))

    return freq, amp


def plot_waveform_fft(
        mseed_file,
        true_label,
        pred_label,
        title,
        savefile
):

    try:

        st = read(mseed_file)

        tr = st[0]

    except Exception as e:

        print(f"Gagal membaca {mseed_file} : {e}")

        return

    time = np.arange(tr.stats.npts) / tr.stats.sampling_rate

    freq, amp = compute_fft(tr)

    dominant_freq = freq[np.argmax(amp)]

    plt.figure(figsize=(11,4))

    # --------------------------
    # Waveform
    # --------------------------

    plt.subplot(1,2,1)
    mask = freq <= 10

    freq = freq[mask]

    amp = amp[mask]

    plt.plot(
        time,
        tr.data,
        color="black",
        linewidth=0.8
    )

    plt.xlabel("Time (s)")

    plt.ylabel("Amplitude")

    plt.title(
        f"Waveform\nTrue={true_label} | Pred={pred_label}"
    )

    # --------------------------
    # FFT
    # --------------------------

    plt.subplot(1,2,2)
    mask = freq <= 10

    freq = freq[mask]

    amp = amp[mask]

    plt.plot(
        freq,
        amp,
        color="royalblue",
        linewidth=1
    )
    plt.xlim(0,10)
    plt.axvline(
        dominant_freq,
        color="red",
        linestyle="--",
        linewidth=1
    )

    plt.text(
        dominant_freq,
        amp.max()*0.90,
        f"{dominant_freq:.2f} Hz",
        rotation=90,
        fontsize=8
    )

    plt.xlabel("Frequency (Hz)")

    plt.ylabel("Amplitude")

    plt.title("Frequency Spectrum")

    plt.suptitle(title)

    plt.tight_layout()

    plt.savefig(
        savefile,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
# ===========================================================================
# MEMBUAT CONTOH HASIL KLASIFIKASI (FIGURE 14)
# ===========================================================================

def create_classification_examples(
        event_test,
        source_test,
        y_true,
        y_pred,
        label_encoder,
        output_folder,
        model_name
):

    save_dir = os.path.join(output_folder, "Figure14", model_name)

    correct_dir = os.path.join(save_dir, "Correct")
    wrong_dir   = os.path.join(save_dir, "Misclassified")

    os.makedirs(correct_dir, exist_ok=True)
    os.makedirs(wrong_dir, exist_ok=True)

    class_names = label_encoder.classes_

    # ==========================================================
    # REPORT DATA
    # ==========================================================
    summary = []

    total_correct = 0
    total_wrong   = 0

    correct_events = {}
    wrong_events   = {}

    class_names = label_encoder.classes_

    for class_id, class_name in enumerate(class_names):
        # folder per kelas
        class_correct_dir = os.path.join(correct_dir, class_name)
        class_wrong_dir   = os.path.join(wrong_dir, class_name)

        os.makedirs(class_correct_dir, exist_ok=True)
        os.makedirs(class_wrong_dir, exist_ok=True)

        correct_events[class_name] = []
        # ======================================================
        # CORRECT CLASSIFICATION
        # ======================================================

        idx_correct = np.where(
            (y_true == class_id) &
            (y_pred == class_id)
        )[0]
        total_class = np.sum(y_true == class_id)

        for i in  idx_correct:

            mseed_file = source_test.iloc[i].split(";")[0]
            event_name = event_test.iloc[i]
            correct_events[class_name].append(event_name)
            plot_waveform_fft(

                mseed_file=mseed_file,

                true_label=class_name,

                pred_label=class_name,

                title=f"{model_name} - Correct Classification",

                savefile=os.path.join(

                    class_correct_dir,

                    f"{event_name}.png"

                )

            )

        # ======================================================
        # MISCLASSIFICATION
        # ======================================================

        idx_wrong = np.where(
            (y_true == class_id) &
            (y_pred != class_id)
        )[0]
        wrong_events[class_name] = []

        for i in  idx_wrong:


            pred_name = label_encoder.inverse_transform(
                [y_pred[i]]

            )[0]

            event_name = event_test.iloc[i]
            wrong_events[class_name].append(
                (event_name, pred_name)
            )

            mseed_file = source_test.iloc[i].split(";")[0]

            plot_waveform_fft(

                mseed_file=mseed_file,

                true_label=class_name,

                pred_label=pred_name,

                title=f"{model_name} - Misclassification",

                savefile=os.path.join(

                    class_wrong_dir,

                    f"{event_name}_True_{class_name}_Pred_{pred_name}.png"

                )

            )
    # ======================================================
    # RINGKASAN PER KELAS
    # ======================================================
        n_correct = len(idx_correct)
        n_wrong   = len(idx_wrong)

        recall = 100 * n_correct / total_class if total_class > 0 else 0

        total_correct += n_correct
        total_wrong += n_wrong

        summary.append({
            "class": class_name,
            "total": total_class,
            "correct": n_correct,
            "wrong": n_wrong,
            "recall": recall
        })

    print()

    print(f"Figure14 selesai dibuat ({model_name})")

    print(f"Lokasi : {save_dir}")
        # ======================================================
    # WRITE SUMMARY REPORT
    # ======================================================

    summary_file = os.path.join(save_dir, "prediction_summary.txt")

    with open(summary_file, "w") as f:

        f.write("=" * 55 + "\n")
        f.write(f"MODEL : {model_name}\n")
        f.write("=" * 55 + "\n\n")

        f.write(
            f"{'Class':<15}"
            f"{'Total':>8}"
            f"{'Correct':>10}"
            f"{'Wrong':>8}"
            f"{'Recall(%)':>12}\n"
        )

        f.write("-" * 55 + "\n")

        for row in summary:

            f.write(
                f"{row['class']:<15}"
                f"{row['total']:>8}"
                f"{row['correct']:>10}"
                f"{row['wrong']:>8}"
                f"{row['recall']:>12.2f}\n"
            )

        f.write("-" * 55 + "\n")

        accuracy = 100 * total_correct / (total_correct + total_wrong)

        f.write(
            f"{'TOTAL':<15}"
            f"{total_correct + total_wrong:>8}"
            f"{total_correct:>10}"
            f"{total_wrong:>8}\n\n"
        )

        f.write(f"Overall Accuracy : {accuracy:.2f} %\n")
    # ======================================================
    # REPORT CORRECT
    # ======================================================

    for class_name in class_names:

        report = os.path.join(
            correct_dir,
            class_name,
            "report.txt"
        )

        with open(report, "w") as f:

            f.write("CORRECTLY CLASSIFIED\n")
            f.write("=" * 40 + "\n")
            f.write(f"Class : {class_name}\n")
            f.write(f"Total : {len(correct_events[class_name])}\n\n")

            for event in correct_events[class_name]:
                f.write(f"{event}\n")
    # ======================================================
    # REPORT MISCLASSIFIED
    # ======================================================

    for class_name in class_names:

        report = os.path.join(
            wrong_dir,
            class_name,
            "report.txt"
        )

        with open(report, "w") as f:

            f.write("MISCLASSIFIED\n")
            f.write("=" * 40 + "\n")
            f.write(f"True Class : {class_name}\n")
            f.write(f"Total : {len(wrong_events[class_name])}\n\n")

            for event, pred in wrong_events[class_name]:

                f.write(
                    f"{event}  -->  Predicted as {pred}\n"
                )
# ===========================================================================
# TAHAP 3 — EVALUASI & VISUALISASI
# ===========================================================================

def plot_confusion_matrix(y_test, y_pred, class_names, title, save_path=None):
    """
    Membuat dan menyimpan plot Confusion Matrix dalam dua tampilan side-by-side:
      - Kiri  : Nilai absolut (jumlah sampel) — ConfusionMatrixDisplay standar.
      - Kanan : Persentase per baris (row-normalized) — seberapa banyak tiap
                kelas aktual diprediksi benar/salah dalam persen.

    Normalisasi per-baris dipilih karena langsung menjawab pertanyaan:
    "Dari semua event X, berapa persen yang diklasifikasikan dengan benar?"
    Ini ekuivalen dengan Recall per kelas dan tidak terpengaruh imbalance.

    Parameter
    ---------
    y_test      : array-like  — Label aktual (integer encoded).
    y_pred      : array-like  — Label hasil prediksi model.
    class_names : list[str]   — Nama kelas sesuai urutan integer.
    title       : str         — Judul utama plot.
    save_path   : str | None  — Path simpan gambar (PNG). None = hanya tampil.
    """
    cm      = confusion_matrix(y_test, y_pred)
    cm_pct  = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100  # row-normalized

    # Ukuran figur menyesuaikan jumlah kelas agar label tidak bertabrakan
    n_cls   = len(class_names)
    cell_w  = max(1.6, 7.0 / n_cls)   # minimal 1.6 inch per kolom
    fig_w   = cell_w * n_cls * 2 + 2   # 2 panel + margin
    fig_h   = max(5.0, cell_w * n_cls + 1.5)

    fig, (ax_abs, ax_pct) = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    # ── Panel kiri: nilai absolut ──────────────────────────────────────
    disp_abs = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp_abs.plot(
        cmap="Blues",
        xticks_rotation=40,
        ax=ax_abs,
        colorbar=False,
    )
    ax_abs.set_title("Jumlah Absolut", fontsize=11, fontweight="bold", pad=8)
    ax_abs.set_xlabel("Prediksi", fontsize=10)
    ax_abs.set_ylabel("Aktual", fontsize=10)
    ax_abs.tick_params(axis="both", labelsize=9)

    # ── Panel kanan: persentase per baris ─────────────────────────────
    im = ax_pct.imshow(cm_pct, interpolation="nearest", cmap="RdYlGn",
                       vmin=0, vmax=100)
    plt.colorbar(im, ax=ax_pct, shrink=0.82, label="% (per baris aktual)")

    # Anotasi nilai persen di setiap sel
    thresh = 50.0   # warna teks: putih untuk sel gelap, hitam untuk sel terang
    for i in range(n_cls):
        for j in range(n_cls):
            val    = cm_pct[i, j]
            color  = "white" if val > thresh else "black"
            weight = "bold"  if i == j     else "normal"    # diagonal = benar
            ax_pct.text(
                j, i, f"{val:.1f}%",
                ha="center", va="center",
                fontsize=max(8, 11 - n_cls),   # font mengecil jika kelas banyak
                color=color, fontweight=weight,
            )

    ax_pct.set_xticks(range(n_cls))
    ax_pct.set_yticks(range(n_cls))
    ax_pct.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax_pct.set_yticklabels(class_names, fontsize=9)
    ax_pct.set_xlabel("Prediksi", fontsize=10)
    ax_pct.set_ylabel("Aktual", fontsize=10)
    ax_pct.set_title("Persentase per Baris (Recall Visual)", fontsize=11,
                     fontweight="bold", pad=8)

    # Garis grid tipis antar sel
    ax_pct.set_xticks(np.arange(n_cls) - 0.5, minor=True)
    ax_pct.set_yticks(np.arange(n_cls) - 0.5, minor=True)
    ax_pct.grid(which="minor", color="white", linewidth=1.5)
    ax_pct.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot: {save_path}")
    plt.close()


def plot_roc_curve(y_test, y_score, class_names, title, save_path=None):
    """
    Membuat dan menyimpan plot ROC Curve (One-vs-Rest untuk multiclass).

    ROC (Receiver Operating Characteristic) Curve menggambarkan trade-off
    antara True Positive Rate (TPR / sensitivitas) dan False Positive Rate (FPR)
    pada berbagai threshold keputusan.

    AUC (Area Under the ROC Curve) mengkuantifikasi kinerja:
      - AUC = 1.0 → Klasifikasi sempurna
      - AUC = 0.5 → Tidak lebih baik dari tebak acak
      - AUC > 0.9 → Excellent untuk kebanyakan aplikasi seismik

    Untuk multiclass, digunakan strategi One-vs-Rest (OvR): setiap kelas
    dievaluasi sebagai "kelas positif" melawan semua kelas lainnya.

    Parameter
    ---------
    y_test      : array-like         — Label aktual (integer).
    y_score     : array (n, n_class) — Probabilitas prediksi per kelas.
    class_names : list[str]          — Nama kelas.
    title       : str                — Judul plot.
    save_path   : str | None         — Path simpan gambar.
    """
    y_test_bin         = label_binarize(y_test, classes=range(len(class_names)))
    fpr, tpr, roc_auc  = {}, {}, {}

    for i in range(len(class_names)):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i]        = auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))
    colors = plt.cm.tab10.colors
    for i, cls in enumerate(class_names):
        plt.plot(
            fpr[i], tpr[i], lw=2, color=colors[i % len(colors)],
            label=f"{cls} (AUC = {roc_auc[i]:.3f})"
        )
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot: {save_path}")
    # plt.show()
    plt.close()


def plot_learning_curve(model, X, y_enc, title, cv, save_path=None, groups=None):
    """
    Membuat dan menyimpan plot Learning Curve.

    Learning Curve menunjukkan bagaimana performa model (training & validation
    accuracy) berubah seiring bertambahnya ukuran data training. Berguna untuk
    mendiagnosis masalah bias-variance:

      Interpretasi:
      - Underfitting  : Training & validation score keduanya rendah dan hampir sama.
                        Solusi: tambah kompleksitas model atau fitur baru.
      - Overfitting   : Training score tinggi, validation score rendah (gap besar).
                        Solusi: tambah data, regularisasi, atau kurangi kompleksitas.
      - Ideal         : Keduanya tinggi dan konvergen (gap kecil).

    Parameter
    ---------
    model     : sklearn estimator  — Model yang akan dievaluasi.
    X         : array-like         — Seluruh data fitur.
    y_enc     : array-like         — Seluruh label integer encoded.
    title     : str                — Judul plot.
    cv        : cross-validator    — Objek StratifiedKFold atau StratifiedGroupKFold.
    save_path : str | None         — Path simpan gambar.
    groups    : array-like | None  — Event groups untuk StratifiedGroupKFold.
    """

    scorer = make_scorer(
        f1_score,
        average="macro",
        zero_division=0
    )

    # ======================================================
    # Training sizes
    # ======================================================
    n_samples = len(X)
    min_samples = max(5 * 2, 10)

    train_sizes = np.linspace(0.2, 1.0, 10)
    train_sizes = train_sizes[
        train_sizes * n_samples * (1 - 1/5) >= min_samples
    ]

    try:

        train_sizes_abs, train_scores, val_scores = learning_curve(
            model,
            X,
            y_enc,
            train_sizes=train_sizes,
            cv=cv,
            scoring=scorer,
            shuffle=True,
            random_state=SEED,
            n_jobs=-1,
            groups=groups,
        )

    except Exception as e:

        print(f"[WARN] Learning curve gagal : {e}")
        return

    # ======================================================
    # Statistics
    # ======================================================
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)
    # Gap pada ukuran training terbesar
    gap = train_mean[-1] - val_mean[-1]

    text = f"Gap: {gap:.3f}"

    # ======================================================
    # Figure
    # ======================================================
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16, 6),
        dpi=300
    )

    # ======================================================
    # LEFT PANEL
    # ======================================================

    ax1.fill_between(
        train_sizes_abs,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
        color="#2196F3"
    )

    ax1.fill_between(
        train_sizes_abs,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.015,
        color="#FF9800"
    )

    ax1.plot(
        train_sizes_abs,
        train_mean,
        "o-",
        color="#2196F3",
        linewidth=2,
        markersize=5,
        label="Training Score"
    )

    ax1.plot(
        train_sizes_abs,
        val_mean,
        "o-",
        color="#FF9800",
        linewidth=2,
        markersize=5,
        label="Validation Score"
    )

    ax1.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax1.set_ylabel("F1-macro Score", fontsize=11)
    ax1.set_title(title, fontsize=13)
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(True, alpha=0.30)
    ax1.set_ylim(0, 1.05)

    ax1.annotate(
        text,
        xy=(
            train_sizes_abs[-1],
            (train_mean[-1] + val_mean[-1]) / 2
        ),
        fontsize=10,
        ha="right",
        color="red",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="lightyellow",
            edgecolor="gray"
        )
    )

    # ======================================================
    # RIGHT PANEL
    # ======================================================

    gap_per_size = train_mean - val_mean

    ax2.plot(
        train_sizes_abs,
        gap_per_size,
        "s-",
        color="#E91E63",
        linewidth=2,
        markersize=5
    )

    ax2.axhline(
        y=0.05,
        color="green",
        linestyle="--",
        alpha=0.70,
        label="Threshold 0.05"
    )

    ax2.fill_between(
        train_sizes_abs,
        0,
        gap_per_size,
        alpha=0.10,
        color="#E91E63"
    )

    ax2.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax2.set_ylabel("Train-Validation Gap (F1-macro)", fontsize=11)
    ax2.set_title(
        title.replace("Learning Curve", "Generalization Gap"),
        fontsize=13
    )
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.30)

    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path,
            dpi=600,
            bbox_inches="tight"
        )
        print(f"   Plot : {save_path}")

    plt.close()

    # ======================================================
    # Diagnosis
    # ======================================================

    if gap > 0.15:

        print(f"[DIAGNOSIS] {title}: OVERFITTING")
        print(f"Gap : {gap:.3f}")

    elif val_mean[-1] < 0.60:

        print(f"[DIAGNOSIS] {title}: UNDERFITTING")
        print(f"Validation Score : {val_mean[-1]:.3f}")

    else:

        print(f"[DIAGNOSIS] {title}: GOOD GENERALIZATION")
        print(f"Gap : {gap:.3f}")

def plot_learning_curve_2(model, X, y, model_name, class_names, output_dir, groups=None):
    """
    Plot learning curve: skor training vs validation sebagai fungsi jumlah sampel.
    Menunjukkan apakah model underfitting, overfitting, atau sudah optimal.

    Referensi:
      - Scikit-learn documentation: Learning Curves
      - Raschka (2018), Model Evaluation, MLxtend
    """
    print(f"\n  Menghitung learning curve untuk {model_name}...")


    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scorer = make_scorer(f1_score, average="macro", zero_division=0)

    # Buat range training sizes
    n_samples = len(X)
    min_samples = max(5 * 2, 10)
    train_sizes = np.linspace(0.2, 1.0, 10)
    # Filter ukuran yang terlalu kecil
    train_sizes = train_sizes[train_sizes * n_samples * (1 - 1/5) >= min_samples]

    try:
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y,
            train_sizes=train_sizes,
            cv=cv,
            scoring=scorer,
            n_jobs=-1,
            random_state=SEED,
            shuffle=True,
            groups=groups,
        )
    except Exception as e:
        print(f"  [WARN] Learning curve gagal: {e}")
        return

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    gap = train_mean - val_mean

    gap_last = gap[-1]

    gap_mean = np.mean(gap)

    gap_std = np.std(gap)
    print(f"Gap = {gap_mean:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Plot 1: Learning Curve (F1-macro) ---
    ax1.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std,
                     alpha=0.20, color="#2196F3")
    ax1.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std,
                     alpha=0.20, color="#FF9800")
    ax1.plot(train_sizes_abs, train_mean, "o-", color="#2196F3",
             linewidth=2, markersize=5, label="Training Score")
    ax1.plot(train_sizes_abs, val_mean, "o-", color="#FF9800",
             linewidth=2, markersize=5, label="Validation Score")

    ax1.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax1.set_ylabel("F1-macro Score", fontsize=11)
    ax1.set_title(f"{model_name} \u2014 Learning Curve", fontsize=13)
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.3, 1.02)

    # Anotasi gap (indikator overfitting)
    ax1.annotate(

        f"Gap akhir : {gap_last:.3f}\n"

        f"Gap rata-rata : {gap_mean:.3f}",

        xy=(train_sizes_abs[-1], train_mean[-1]),

        xytext=(-120,-35),

        textcoords="offset points",

        fontsize=10,

        bbox=dict(

        boxstyle="round",

        facecolor="lightyellow",

        edgecolor="orange"

    )

)
    # --- Plot 2: Scalability (waktu tidak tersedia, gunakan gap per size) ---
    gap_per_size = train_mean - val_mean
    ax2.plot(train_sizes_abs, gap_per_size, "s-", color="#E91E63",
             linewidth=2, markersize=5)
    ax2.axhline(y=0.05, color="green", linestyle="--", alpha=0.7, label="Threshold 0.05")
    ax2.fill_between(train_sizes_abs, 0, gap_per_size, alpha=0.1, color="#E91E63")
    ax2.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax2.set_ylabel("Train-Validation Gap (F1-macro)", fontsize=11)
    ax2.set_title(f"{model_name} \u2014 Generalization Gap", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name.lower().replace(' ', '_')}_learning_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # Diagnosis otomatis
    if gap_mean > 0.15:
        print(f"  [DIAGNOSIS] {model_name}: Kemungkinan OVERFITTING")
        print(f"              Gap rata-rata = {gap_mean:.3f}")
        print(f"              Gap terakhir  = {gap_last:.3f}")
        print("              Saran: tambah data, kurangi kompleksitas model, atau gunakan regularisasi.")

    elif val_mean[-1] < 0.7:
        print(f"  [DIAGNOSIS] {model_name}: Kemungkinan UNDERFITTING")
        print(f"              Validation Score = {val_mean[-1]:.3f}")
        print("              Saran: tambah fitur atau tingkatkan kompleksitas model.")

    else:
        print(f"  [DIAGNOSIS] {model_name}: Model memiliki kemampuan generalisasi yang baik.")
        print(f"              Gap rata-rata = {gap_mean:.3f}")
        print(f"              Gap terakhir  = {gap_last:.3f}")


def plot_class_distribution(y_series, class_names, save_path=None):
    """
    Membuat plot distribusi kelas (jumlah sampel per kelas) dalam dataset.

    Visualisasi ini penting untuk:
      1. Mendeteksi class imbalance (ketidakseimbangan kelas), yang mempengaruhi
         pemilihan metode oversampling (SMOTE) dan metrik evaluasi (f1_macro).
      2. Memahami komposisi dataset seismik (seberapa banyak setiap jenis event).

    Dalam dataset Merapi: VTB biasanya dominan, diikuti Rockfall, Regional_Earthquake,
    dan Multiphase paling sedikit.

    Parameter
    ---------
    y_series    : pd.Series   — Kolom label string dari DataFrame.
    class_names : list[str]   — Urutan kelas untuk sumbu x.
    save_path   : str | None  — Path simpan gambar.
    """
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x=y_series, order=class_names, palette="Set2")
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center", va="bottom", fontsize=11
        )
    plt.title("Distribusi Kelas dalam Dataset", fontsize=13, fontweight="bold")
    plt.xlabel("Kelas", fontsize=12)
    plt.ylabel("Jumlah Sampel", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot: {save_path}")
    # plt.show()
    plt.close()

def plot_data_distribution_2(df, feature_cols, class_col, output_dir, level_name=""):
    """
    Visualisasi distribusi data training secara komprehensif.
    Menghasilkan 4 subplot:
      1. Distribusi jumlah sampel per kelas (bar + pie)
      2. Distribusi fitur-fitur penting (violin plot)
      3. Korelasi antar fitur top (heatmap)
      4. PCA 2D scatter plot per kelas

    Referensi:
      - Habbak et al. (2024), Nature Sci. Rep. — pentingnya analisis distribusi fitur
      - Sidik et al. (2023), Acta Geophysica — visualisasi data seismik vulkanik
    """
    print(f"\n  Membuat visualisasi distribusi data {level_name}...")

    class_names = sorted(df[class_col].unique())
    class_counts = df[class_col].value_counts().reindex(class_names)
    n_classes = len(class_names)
    colors = plt.cm.Set2(np.linspace(0, 0.85, n_classes))

    # ===== FIGURE 1: Distribusi kelas + ringkasan =====
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1a. Bar chart distribusi kelas
    bars = axes[0].bar(range(n_classes), class_counts.values, color=colors, edgecolor="gray", linewidth=0.5)
    axes[0].set_xticks(range(n_classes))
    axes[0].set_xticklabels(class_names, rotation=25, ha="right", fontsize=9)
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_title(f"Distribusi Kelas {level_name}")
    for i, (bar, cnt) in enumerate(zip(bars, class_counts.values)):
        pct = 100 * cnt / len(df)
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].grid(True, alpha=0.3, axis="y")

    # 1b. Pie chart
    wedges, texts, autotexts = axes[1].pie(
        class_counts.values, labels=class_names, autopct="%1.1f%%",
        colors=colors, startangle=90, textprops={"fontsize": 9},
    )
    axes[1].set_title(f"Proporsi Kelas {level_name}")

    # 1c. Imbalance ratio
    max_count = class_counts.max()
    ratios = max_count / class_counts.values
    axes[2].barh(range(n_classes), ratios, color=colors, edgecolor="gray", linewidth=0.5)
    axes[2].set_yticks(range(n_classes))
    axes[2].set_yticklabels(class_names, fontsize=9)
    axes[2].set_xlabel("Imbalance Ratio (vs kelas terbesar)")
    axes[2].set_title("Rasio Ketidakseimbangan Kelas")
    for i, r in enumerate(ratios):
        axes[2].text(r + 0.05, i, f"{r:.2f}x", va="center", fontsize=9)
    axes[2].axvline(x=1.0, color="green", linestyle="--", alpha=0.5)
    axes[2].grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(output_dir, f"data_distribution_classes_{level_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # Nama tampilan grafik saja; nama kolom asli untuk dataset/model tidak diubah.
    FEATURE_DISPLAY_NAMES = {
        "Mean": "Mean",
        "Standard_Deviation": "Standard\nDeviation",
        "Maximum_Amplitude": "Maximum\nAmplitude",
        "Kurtosis": "Kurtosis",
        "Skewness": "Skewness",
        "Zero_Crossing_Rate": "Zero Crossing\nRate",
        "Dominant_Frequency": "Dominant\nFrequency",
        "Spectral_Entropy": "Spectral\nEntropy",
        "RMS_Bandwidth": "RMS\nBandwidth",
        "Spectral_Centroid": "Spectral\nCentroid",
        "Spectral_Energy": "Spectral\nEnergy",
        "Back_Azimuth": "Back\nAzimuth",
        "Slowness": "Slowness",
        "Beam_Power": "Beam\nPower",
    }

    # ===== FIGURE 2: Distribusi fitur-fitur representatif =====
    # Pilih fitur yang paling diskriminatif menggunakan ANOVA F-test
    X_feat = df[feature_cols].values
    y_feat = df[class_col].values
    try:
        selector = SelectKBest(f_classif, k=min(8, len(feature_cols)))
        selector.fit(X_feat, y_feat)
        top_indices = np.argsort(selector.scores_)[::-1][:8]
        top_feat_names = [feature_cols[i] for i in top_indices]
    except Exception:
        top_feat_names = feature_cols[:8]

    n_top = len(top_feat_names)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for i, feat_name in enumerate(top_feat_names):
        if i >= 8:
            break
        data_per_class = []
        for cls in class_names:
            data_per_class.append(df[df[class_col] == cls][feat_name].values)

        parts = axes[i].violinplot(data_per_class, positions=range(n_classes), showmeans=True, showmedians=True)
        for j, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(colors[j])
            pc.set_alpha(0.7)
        parts["cmeans"].set_color("red")
        parts["cmedians"].set_color("blue")

        axes[i].set_xticks(range(n_classes))
        axes[i].set_xticklabels(class_names, rotation=25, ha="right", fontsize=8)
        axes[i].set_title(FEATURE_DISPLAY_NAMES.get(feat_name, feat_name.replace("_", "\\n")), fontsize=10, pad=8)
        axes[i].grid(True, alpha=0.3, axis="y")

    # Kosongkan subplot yang tidak terpakai
    for i in range(n_top, 8):
        axes[i].set_visible(False)

    fig.suptitle(f"Distribusi Top-{n_top} Fitur Paling Diskriminatif {level_name}", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, f"data_distribution_features_{level_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # ===== FIGURE 3: Korelasi SEMUA fitur + PCA =====
    # Gunakan SEMUA fitur yang tersedia (bukan top-12 hardcoded)
    # → Saat FK nonaktif  : 11 fitur
    # → Saat FK aktif     : 14 fitur (+ Back_Azimuth, Slowness, Beam_Power)
    # → Jika ada tambahan : otomatis ikut tampil
    all_feat_cols = feature_cols   # tidak di-slice, pakai semua

    n_all_feats = len(all_feat_cols)

    # Ukuran figur disesuaikan otomatis dengan jumlah fitur
    # agar label tidak bertabrakan dan anotasi masih terbaca
    _cell    = 0.65                        # inch per sel heatmap
    _hm_side = _cell * n_all_feats + 2.0  # sisi persegi heatmap
    _hm_side = max(_hm_side, 7.0)         # minimal 7 inch
    _fig_w   = _hm_side + 6.5             # +6.5 untuk panel PCA di sebelah kanan

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(_fig_w, _hm_side),
        gridspec_kw={"width_ratios": [_hm_side, 5.5]},  # heatmap lebih lebar
    )

    # 3a. Heatmap korelasi — SEMUA fitur (lower triangle)
    corr_matrix = df[all_feat_cols].corr()
    mask_triu   = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    # Ukuran font anotasi menyesuaikan jumlah fitur
    annot_fs = max(5, 9 - n_all_feats // 3)

    sns.heatmap(
        corr_matrix,
        mask=mask_triu,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax1,
        xticklabels=[FEATURE_DISPLAY_NAMES.get(n, n.replace("_", "\n")) for n in all_feat_cols],
        yticklabels=[FEATURE_DISPLAY_NAMES.get(n, n.replace("_", " ")) for n in all_feat_cols],
        annot_kws={"fontsize": annot_fs},
        linewidths=0.4,
        linecolor="white",
        square=True,                    # sel persegi agar konsisten
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    )
    ax1.set_title(
        f"Korelasi Semua Fitur ({n_all_feats} fitur) {level_name}",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax1.tick_params(axis="x", labelsize=8, rotation=0, pad=5)
    ax1.tick_params(axis="y", labelsize=8, rotation=0, pad=5)

    # 3b. PCA 2D scatter (tidak berubah, hanya dipindahkan ke ax2)
    scaler_pca   = StandardScaler()
    X_scaled_pca = scaler_pca.fit_transform(X_feat)
    pca          = PCA(n_components=2, random_state=SEED)
    X_pca        = pca.fit_transform(X_scaled_pca)

    for i, cls in enumerate(class_names):
        mask_cls = y_feat == cls
        ax2.scatter(
            X_pca[mask_cls, 0], X_pca[mask_cls, 1],
            c=[colors[i]], label=cls, alpha=0.6,
            edgecolors="white", linewidth=0.5, s=40,
        )
    ax2.set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)", fontsize=11)
    ax2.set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)", fontsize=11)
    ax2.set_title(f"PCA 2D Projection {level_name}", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout(pad=2.0)
    path = os.path.join(
        output_dir,
        f"data_distribution_corr_pca_{level_name.lower().replace(' ', '_')}.png",
    )
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # Print ringkasan statistik
    print(f"\n  --- Ringkasan Data {level_name} ---")
    print(f"    Total sampel       : {len(df)}")
    print(f"    Jumlah fitur       : {len(feature_cols)}")
    print(f"    Jumlah kelas       : {n_classes}")
    for cls, cnt in class_counts.items():
        print(f"    {cls:20s}: {cnt:4d} ({100*cnt/len(df):.1f}%)")
    imbalance = class_counts.max() / class_counts.min()
    print(f"    Rasio imbalance    : {imbalance:.2f}x")
    print(f"    PCA variance ratio : PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%")

def plot_sample_traces():
    """
    Membaca satu file MiniSEED per kelas dan memplot waveform + spektrum.
    Kelas: Gempa Bumi, Vulkanik-MP, Vulkanik-RF, Vulkanik-VTB
    """

    PLOT_DURATION_S = 120

    print("=" * 60)
    print("PLOT SAMPEL TRACE PER KELAS")
    print("=" * 60)

    class_sources = {
        "Gempa Bumi":   os.path.join("data_training", "Regional_Earthquake",),
        "Vulkanik-MP":  os.path.join("data_training", "Multiphase" ),
        "Vulkanik-RF":  os.path.join("data_training", "Rockfall" ),
        "Vulkanik-VTB": os.path.join("data_training", "VTB" ),
    }

    class_colors = {
        "Gempa Bumi":   "#2196F3",  # biru
        "Vulkanik-MP":  "#E91E63",  # merah muda
        "Vulkanik-RF":  "#FF9800",  # oranye
        "Vulkanik-VTB": "#4CAF50",  # hijau
    }

    # Ambil satu file per kelas
    samples = {}
    for cls, folder in class_sources.items():
        if not os.path.exists(folder):
            print(f"  [!] Folder tidak ditemukan: {folder}")
            continue
        files = [
            f for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f)) and not f.startswith(".")
        ]
        if not files:
            print(f"  [!] Tidak ada file di: {folder}")
            continue
        samples[cls] = os.path.join(folder, sorted(files)[0])
        print(f"  {cls}: {sorted(files)[0]}")

    if not samples:
        print("  ERROR: Tidak ada sampel ditemukan.")
        return

    n_classes = len(samples)
    fig = plt.figure(figsize=(15, 3.8 * n_classes))
    gs  = gridspec.GridSpec(n_classes, 2, width_ratios=[3, 1],
                            hspace=0.6, wspace=0.3)

    for idx, (cls, filepath) in enumerate(samples.items()):
        color = class_colors.get(cls, "#607D8B")

        # Baca waveform; tidak menerapkan bandpass filter ulang.
        try:
            st = read(filepath)
            st.merge(fill_value=0)
            st.detrend("demean")
            st.detrend("linear")
            st.taper(max_percentage=0.05, type="cosine")

            for tr in st:
                if tr.stats.sampling_rate != 100:
                    tr.resample(100)
            # Tidak melakukan bandpass filter ulang pada visualisasi.
            # Data diasumsikan sudah difilter 1–20 Hz pada tahap dataset.

            sr   = 100
            data = np.array(st[0].data, dtype=np.float64)  # full length, no truncation

        except Exception as e:
            print(f"  [!] Gagal memuat: {cls} — {e}")
            continue

        # âœ… Take up to PLOT_DURATION_S seconds from the center of the signal
        plot_samples = int(PLOT_DURATION_S * sr)
        if len(data) >= plot_samples:
            start = (len(data) - plot_samples) // 2
            data  = data[start : start + plot_samples]
        # if shorter than 120s, just use whatever is available

        t = np.arange(len(data)) / sr

        # --- Subplot kiri: waveform ---
        ax_wave = fig.add_subplot(gs[idx, 0])
        ax_wave.plot(t, data, color=color, linewidth=0.7, alpha=0.9)
        ax_wave.set_title(
            f"{cls}  —  {os.path.basename(filepath)}",
            fontsize=10, fontweight="bold", loc="left", pad=4
        )
        ax_wave.set_xlabel("Waktu (detik)", fontsize=8)
        ax_wave.set_ylabel("Amplitudo", fontsize=8)
        ax_wave.tick_params(labelsize=7)
        ax_wave.grid(True, alpha=0.3)
        ax_wave.margins(x=0)
        ax_wave.annotate(
            f"SR = {sr:.0f} Hz  |  Durasi = {len(data)/sr:.1f} s",
            xy=(0.99, 0.97), xycoords="axes fraction",
            ha="right", va="top", fontsize=7.5, color="gray",
        )

        # --- Subplot kanan: spektrum frekuensi ---
        ax_spec = fig.add_subplot(gs[idx, 1])
        n       = len(data)
        fft_mag = np.abs(np.fft.rfft(data))
        freqs   = np.fft.rfftfreq(n, d=1.0 / sr)

        mask = freqs <= 5  # tampilkan 0â€“30 Hz
        ax_spec.plot(freqs[mask], fft_mag[mask],
                     color=color, linewidth=0.8, alpha=0.9)
                     
        ax_spec.set_xlabel("Frekuensi (Hz)", fontsize=8)
        ax_spec.set_ylabel("|FFT|", fontsize=8)
        ax_spec.set_title("Spektrum", fontsize=9, pad=4)
        ax_spec.tick_params(labelsize=7)
        ax_spec.grid(True, alpha=0.3)
        ax_spec.margins(x=0)

    fig.suptitle(
        "Sampel Waveform & Spektrum per Kelas (setelah preprocessing)",
        fontsize=13, fontweight="bold", y=1.01
    )

    path = os.path.join("output", "plots", "sample_traces_per_class.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {path}")

# ===========================================================================
# PLOT: SPLIT MODEL COMPARISON (SVM vs XGBoost per Kelas)
# ===========================================================================

def plot_split_model_comparison(y_test, svm_pred, xgb_pred, class_names, test_size, output_plots):
    """
    Membuat figure 4-subplot (Precision | Recall | F1-Score | Accuracy) yang
    membandingkan SVM vs XGBoost per kelas.

    Parameter
    ---------
    y_test      : array-like   — Label aktual (integer encoded).
    svm_pred    : array-like   — Prediksi SVM.
    xgb_pred    : array-like   — Prediksi XGBoost.
    class_names : list[str]    — Nama kelas dari LabelEncoder.
    test_size   : float        — Proporsi test set (misal 0.4 → "Split 60/40").
    output_plots: str          — Folder tujuan simpan gambar.

    Output
    ------
    split_model_comparison_{train_pct}_{test_pct}.png
    """
    _display_map = {
        "Regional_Earthquake":   "RE",
        "Multiphase": "MP",
        "Rockfall":   "RF",
        "VTB":        "VTB",
    }

    # ── Hitung metrik per kelas ──────────────────────────────────────────
    svm_prec, svm_rec, svm_f1, _ = precision_recall_fscore_support(
        y_test, svm_pred, average=None, zero_division=0
    )
    xgb_prec, xgb_rec, xgb_f1, _ = precision_recall_fscore_support(
        y_test, xgb_pred, average=None, zero_division=0
    )

    # Accuracy per kelas = diagonal CM / jumlah aktual per kelas
    svm_cm  = confusion_matrix(y_test, svm_pred)
    xgb_cm  = confusion_matrix(y_test, xgb_pred)
    svm_acc = svm_cm.diagonal() / svm_cm.sum(axis=1)
    xgb_acc = xgb_cm.diagonal() / xgb_cm.sum(axis=1)

    # ── Label & judul ────────────────────────────────────────────────────
    n_classes  = len(class_names)
    x          = np.arange(n_classes)
    width      = 0.35
    train_pct  = int(round((1 - test_size) * 100))
    test_pct   = int(round(test_size * 100))

    xlabel_list  = []
    legend_parts = []
    for i, cn in enumerate(class_names):
        short = _display_map.get(cn, cn)
        xlabel_list.append(f"Class {i}\n({short})")
        legend_parts.append(f"{i}: {short}")

    title_main = f"Perbandingan SVM vs XGBoost per Kelas \u2014 Split {train_pct}/{test_pct}"
    title_sub  = "(" + " | ".join(legend_parts) + ")"

    SVM_COLOR = "#4472C4"   # biru
    XGB_COLOR = "#ED7D31"   # oranye

    metrics = [
        ("Precision", svm_prec, xgb_prec),
        ("Recall",    svm_rec,  xgb_rec),
        ("F1-Score",  svm_f1,   xgb_f1),
        ("Accuracy",  svm_acc,  xgb_acc),   # ← subplot ke-4
    ]

    # ── Plot ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), sharey=False)
    fig.suptitle(f"{title_main}\n{title_sub}", fontsize=13, fontweight="bold", y=1.03)

    for ax, (metric_name, svm_vals, xgb_vals) in zip(axes, metrics):
        bars_svm = ax.bar(x - width / 2, svm_vals, width,
                          label="SVM", color=SVM_COLOR, zorder=3)
        bars_xgb = ax.bar(x + width / 2, xgb_vals, width,
                          label="XGBoost", color=XGB_COLOR, zorder=3)

        # Anotasi nilai di atas setiap bar
        for bar in bars_svm:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )
        for bar in bars_xgb:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

        ax.set_title(metric_name, fontsize=12, fontweight="bold", pad=8)
        ax.set_ylabel(metric_name, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabel_list, fontsize=9)
        ax.set_ylim(0.0, 1.15)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
        ax.grid(True, alpha=0.3, axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(
        output_plots, f"split_model_comparison_{train_pct}_{test_pct}.png"
    )
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {save_path}")


# ===========================================================================
# REPORT: EVALUATION REPORT (.txt)
# ===========================================================================

def save_evaluation_report(
    y_test, svm_pred, xgb_pred,
    svm_cv_scores, xgb_cv_scores,
    svm_best_params, xgb_best_params,
    class_names, test_size, output_plots,
):
    """
    Menyimpan laporan evaluasi lengkap dalam format .txt.

    Isi Laporan
    -----------
    - Header: tanggal, jumlah sampel, split ratio
    - Per model (SVM & XGBoost):
        * Akurasi keseluruhan
        * CV Accuracy mean ± std
        * Best hyperparameters
        * Classification report (precision / recall / F1 / support)
        * Confusion matrix
        * Akurasi per kelas
    - Footer

    Parameter
    ---------
    y_test           : array-like   — Label aktual.
    svm_pred         : array-like   — Prediksi SVM.
    xgb_pred         : array-like   — Prediksi XGBoost.
    svm_cv_scores    : array-like   — Skor CV SVM (dari cross_val_score).
    xgb_cv_scores    : array-like   — Skor CV XGBoost.
    svm_best_params  : dict         — Best params GridSearchCV SVM.
    xgb_best_params  : dict         — Best params GridSearchCV XGBoost.
    class_names      : list[str]    — Nama kelas dari LabelEncoder.
    test_size        : float        — Proporsi test set.
    output_plots     : str          — Folder tujuan simpan file.

    Output
    ------
    evaluation_report_{train_pct}_{test_pct}.txt
    """
    train_pct = int(round((1 - test_size) * 100))
    test_pct  = int(round(test_size * 100))
    sep       = "=" * 70
    sep_thin  = "-" * 70

    lines = []
    lines += [
        sep,
        "  SEISMIC EVENT CLASSIFICATION — EVALUATION REPORT",
        f"  Split: {train_pct}% Train / {test_pct}% Test",
        sep,
        f"  Generated   : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Test events (aggregated): {len(y_test)}",
        f"  Classes     : {list(class_names)}",
        "",
    ]

    model_runs = [
        ("SVM-RBF",  svm_pred,  svm_cv_scores,  svm_best_params),
        ("XGBoost",  xgb_pred,  xgb_cv_scores,  xgb_best_params),
    ]

    for model_name, y_pred, cv_scores, best_params in model_runs:
        cm        = confusion_matrix(y_test, y_pred)
        class_acc = cm.diagonal() / cm.sum(axis=1) * 100

        lines += [
            sep,
            f"  MODEL: {model_name}",
            sep,
            "",
            f"  Overall Accuracy  : {accuracy_score(y_test, y_pred):.4f}",
            f"  CV Accuracy (5-fold) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
            f"  Best Params       : {best_params}",
            "",
            "  Classification Report:",
            "  " + sep_thin,
        ]

        report_lines = classification_report(
            y_test, y_pred, target_names=class_names, digits=3
        ).splitlines()
        lines += ["  " + ln for ln in report_lines]

        lines += [
            "",
            "  Confusion Matrix:",
            "  " + sep_thin,
        ]

        n_classes = len(class_names)

        # Header kolom
        col_w = max(len(cn) for cn in class_names) + 2
        header_row = "  " + " " * (col_w + 2) + "  ".join(
            f"{cn:>{col_w}}" for cn in class_names
        )
        lines.append(header_row)
        lines.append("  " + " " * (col_w + 2) + sep_thin[:n_classes * (col_w + 2)])

        for i, row in enumerate(cm):
            row_str = (
                "  "
                + f"{class_names[i]:<{col_w}}| "
                + "  ".join(f"{v:>{col_w}d}" for v in row)
            )
            lines.append(row_str)

        lines += [
            "",
            "  Per-Class Accuracy:",
            "  " + sep_thin,
        ]
        for cn, acc in zip(class_names, class_acc):
            lines.append(f"    {cn:<20s}: {acc:.2f}%")

        lines.append("")

    lines += [sep, "  END OF REPORT", sep]

    report_path = os.path.join(
        output_plots, f"evaluation_report_{train_pct}_{test_pct}.txt"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"   Report: {report_path}")




def save_partition_evaluation(y_true, y_pred, y_prob, class_names, model_name,
                              partition_name, output_dir):
    """
    Menyimpan evaluasi satu partisi secara mandiri:
    confusion matrix, ROC, metrik agregat, dan classification report.
    partition_name: 'Training' atau 'Testing'.
    """
    os.makedirs(output_dir, exist_ok=True)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = np.arange(len(class_names))

    # Confusion matrix
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        f"{model_name} - Confusion Matrix ({partition_name})",
        os.path.join(output_dir, f"confusion_matrix_{model_name.lower().replace('-', '_').replace(' ', '_')}.png")
    )

    # ROC; ROC multiclass memerlukan kelas positif dan negatif pada partisi.
    roc_path = os.path.join(
        output_dir, f"roc_{model_name.lower().replace('-', '_').replace(' ', '_')}.png"
    )
    try:
        plot_roc_curve(
            y_true, y_prob, class_names,
            f"{model_name} - ROC Curve ({partition_name})", roc_path
        )
    except Exception as exc:
        # Pada split kecil (khususnya 90:10), suatu kelas mungkin tidak muncul
        # di partisi testing sehingga ROC kelas tersebut tidak terdefinisi.
        plt.figure(figsize=(8, 4))
        plt.axis("off")
        plt.text(
            0.5, 0.5,
            "ROC multiclass tidak dapat dihitung untuk partisi ini.\n"
            "Kemungkinan ada kelas yang tidak memiliki sampel positif/negatif.\n"
            f"Detail: {exc}",
            ha="center", va="center", wrap=True
        )
        plt.tight_layout()
        plt.savefig(roc_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"   [WARN] ROC {partition_name} {model_name}: {exc}")

    # Aggregate metrics
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics = pd.DataFrame([{
        "Partition": partition_name,
        "Model": model_name,
        "N_Samples": len(y_true),
        "Accuracy": acc,
        "Balanced_Accuracy": bal_acc,
        "Precision_Macro": p_macro,
        "Recall_Macro": r_macro,
        "F1_Macro": f1_macro,
        "Precision_Weighted": p_weighted,
        "Recall_Weighted": r_weighted,
        "F1_Weighted": f1_weighted,
    }])
    metric_path = os.path.join(
        output_dir, f"metrics_{model_name.lower().replace('-', '_').replace(' ', '_')}.csv"
    )
    metrics.to_csv(metric_path, index=False)

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=list(class_names),
        digits=4, zero_division=0
    )
    report_path = os.path.join(
        output_dir, f"classification_report_{model_name.lower().replace('-', '_').replace(' ', '_')}.txt"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{model_name} — {partition_name} Evaluation\n")
        f.write("=" * 65 + "\n")
        f.write(f"Jumlah sampel: {len(y_true)}\n\n")
        f.write(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        f.write("\n\nClassification report per kelas:\n")
        f.write(report)
        f.write("\n")
    print(f"   {partition_name} report: {report_path}")
    return metrics


def run_evaluation(output_csv, model_output, output_plots, test_size=None, random_state=42):
    """
    Menjalankan evaluasi lengkap dan menghasilkan semua plot visualisasi.
    MODIFIED: Works with event-level models and data. All evaluations and plots
    are inherently at the event level.

    Plot yang Dihasilkan
    --------------------
    - class_dist.png, cm_*.png, roc_*.png, lc_*.png, etc.

    Parameter
    ---------
    output_csv   : str  — Path CSV dataset (event-level).
    model_output : str  — Folder berisi seismic_models.joblib.
    output_plots : str  — Folder tujuan simpan plot.
    test_size    : float | None — Proporsi test set (diambil dari model jika None).
    random_state : int  — Seed untuk reproduktivitas.
    """
    print()
    print("=" * 60)
    print("TAHAP 3: EVALUASI & VISUALISASI (EVENT-LEVEL)")
    print("=" * 60)
    print(f"  Input model  : {model_output}")
    print(f"  Input data   : {output_csv}")
    print(f"  Output plots : {output_plots}")
    print()

    os.makedirs(output_plots, exist_ok=True)
    model_path = os.path.join(model_output, "seismic_models.joblib")

    if not os.path.exists(model_path):
        print(f"  [ERROR] File model tidak ditemukan: {model_path}")
        return

    # Load model and event-level test data
    data = joblib.load(model_path)
    le = data["label_encoder"]
    X_test = data["X_test"]
    y_test = data["y_test"]  # Already event-level
    event_test = data["event_test"]
    source_test = data["source_test"]
    svm_model = data["svm_best"]
    xgb_model = data["xgb_best"]
    feature_cols = data["feature_cols"]
    if test_size is None:
        test_size = data.get("test_size", TEST_SIZE)

    # Hasil TRAINING dan TESTING disimpan terpisah di dalam folder output lama.
    # Learning curve tetap dihitung hanya dari data training/CV, bukan data test.
    training_dir = os.path.join(output_plots, "Training")
    testing_dir = os.path.join(output_plots, "Testing")
    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(testing_dir, exist_ok=True)

    X_train_eval = data.get("X_train")
    y_train_eval = data.get("y_train")
    if X_train_eval is None or y_train_eval is None:
        train_csv = os.path.join(model_output, "training_data.csv")
        train_df_eval = pd.read_csv(train_csv)
        X_train_eval = train_df_eval[feature_cols].replace([np.inf, -np.inf], np.nan)
        valid_rows = X_train_eval.notna().all(axis=1) & train_df_eval["Label"].notna()
        X_train_eval = X_train_eval.loc[valid_rows]
        y_train_eval = le.transform(train_df_eval.loc[valid_rows, "Label"])
    y_train_eval = np.asarray(y_train_eval, dtype=int)

    # Prediksi training untuk melaporkan kinerja pada data yang dipakai melatih model.
    # Angka ini bukan estimasi generalisasi; hasil testing tetap dilaporkan terpisah.
    svm_train_pred = svm_model.predict(X_train_eval)
    xgb_train_pred = xgb_model.predict(X_train_eval)
    svm_train_prob = svm_model.predict_proba(X_train_eval)
    xgb_train_prob = xgb_model.predict_proba(X_train_eval)

    # Predict on the held-out event-level test set
    svm_pred = svm_model.predict(X_test)
    xgb_pred = xgb_model.predict(X_test)
    # ==========================================================
    # FIGURE 14
    # Waveform + Frequency Spectrum
    # ==========================================================

    create_classification_examples(

        event_test=event_test,

        source_test=source_test,

        y_true=y_test,

        y_pred=svm_pred,

        label_encoder=le,

        output_folder=output_plots,

        model_name="SVM"

    )


    create_classification_examples(

        event_test=event_test,

        source_test=source_test,

        y_true=y_test,

        y_pred=xgb_pred,

        label_encoder=le,

        output_folder=output_plots,

        model_name="XGBoost"

    )
    svm_prob = svm_model.predict_proba(X_test)
    xgb_prob = xgb_model.predict_proba(X_test)

    # Laporan dan gambar mandiri untuk TRAINING.
    train_metric_frames = [
        save_partition_evaluation(
            y_train_eval, svm_train_pred, svm_train_prob, le.classes_,
            "SVM-RBF", "Training", training_dir
        ),
        save_partition_evaluation(
            y_train_eval, xgb_train_pred, xgb_train_prob, le.classes_,
            "XGBoost", "Training", training_dir
        ),
    ]

    # Laporan dan gambar mandiri untuk TESTING (holdout yang tidak dipakai tuning).
    test_metric_frames = [
        save_partition_evaluation(
            y_test, svm_pred, svm_prob, le.classes_,
            "SVM-RBF", "Testing", testing_dir
        ),
        save_partition_evaluation(
            y_test, xgb_pred, xgb_prob, le.classes_,
            "XGBoost", "Testing", testing_dir
        ),
    ]

    pd.concat(train_metric_frames, ignore_index=True).to_csv(
        os.path.join(training_dir, "metrics_training_all_models.csv"), index=False
    )
    pd.concat(test_metric_frames, ignore_index=True).to_csv(
        os.path.join(testing_dir, "metrics_testing_all_models.csv"), index=False
    )

    print(f"  Evaluasi pada {len(y_test)} event.")
    print()

    # Plotting (all functions now receive event-level data)
    print("  Membuat plot evaluasi...")
    
    # Plot Confusion Matrices
    plot_confusion_matrix(y_test, svm_pred, le.classes_, "SVM-RBF - Confusion Matrix (Event Level)",
                          os.path.join(output_plots, "cm_svm.png"))
    plot_confusion_matrix(y_test, xgb_pred, le.classes_, "XGBoost - Confusion Matrix (Event Level)",
                          os.path.join(output_plots, "cm_xgboost.png"))

    # Plot ROC Curves
    plot_roc_curve(y_test, svm_prob, le.classes_, "SVM-RBF - ROC Curve (Event Level)",
                   os.path.join(output_plots, "roc_svm.png"))
    plot_roc_curve(y_test, xgb_prob, le.classes_, "XGBoost - ROC Curve (Event Level)",
                   os.path.join(output_plots, "roc_xgboost.png"))

    # Learning curve dan CV hanya menggunakan training set.
    # Holdout test tidak boleh ikut dalam fitting/validasi silang.
    if "X_train" in data and "y_train" in data:
        X_train_eval = data["X_train"]
        y_train_eval = np.asarray(data["y_train"])
    else:
        train_csv = os.path.join(model_output, "training_data.csv")
        train_df_eval = pd.read_csv(train_csv)
        X_train_eval = train_df_eval[feature_cols].replace([np.inf, -np.inf], np.nan)
        valid_rows = X_train_eval.notna().all(axis=1) & train_df_eval["Label"].notna()
        X_train_eval = X_train_eval.loc[valid_rows]
        y_train_eval = le.transform(train_df_eval.loc[valid_rows, "Label"])

    train_counts_eval = pd.Series(y_train_eval).value_counts()
    cv_n = min(5, int(train_counts_eval.min()))
    if cv_n >= 2:
        cv_lc = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=random_state)
        plot_learning_curve(svm_model, X_train_eval, y_train_eval, "SVM-RBF - Learning Curve (Training Only)", cv_lc,
                            os.path.join(training_dir, "learning_curve_svm.png"))
        plot_learning_curve(xgb_model, X_train_eval, y_train_eval, "XGBoost - Learning Curve (Training Only)", cv_lc,
                            os.path.join(training_dir, "learning_curve_xgboost.png"))
    else:
        print("[WARN] Learning curve dilewati: jumlah kelas terkecil tidak cukup untuk CV.")

    # Distribusi seluruh dataset boleh ditampilkan sebagai deskripsi, bukan untuk fitting.
    df_full = pd.read_csv(output_csv)
    plot_class_distribution(df_full["Label"], le.classes_,
                            os.path.join(output_plots, "class_distribution.png"))
    plot_split_model_comparison(y_test, svm_pred, xgb_pred, le.classes_, test_size, output_plots)

    # CV tambahan hanya pada training subset. Ini tidak menggantikan holdout test.
    print("\n  Menghitung skor CV tambahan pada training set saja...")
    cv_report = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=random_state)
    svm_cv_scores = cross_val_score(svm_model, X_train_eval, y_train_eval, cv=cv_report, scoring="accuracy")
    xgb_cv_scores = cross_val_score(xgb_model, X_train_eval, y_train_eval, cv=cv_report, scoring="accuracy")

    save_evaluation_report(
        y_test,
        svm_pred,
        xgb_pred,
        svm_cv_scores,
        xgb_cv_scores,
        svm_model.get_params(),
        xgb_model.get_params(),
        le.classes_,
        test_size,
        output_plots
    )

    print("\n✅ Evaluasi selesai.")


# ===========================================================================
# TAHAP 5 — BLIND TEST
# ===========================================================================

def save_blind_test_report(y_true, svm_pred, xgb_pred, class_names,
                            svm_cv_scores, xgb_cv_scores,
                            blind_size, output_dir):
    """
    Menyimpan laporan blind test ke file .txt.
    """
    sep      = "=" * 70
    sep_thin = "-" * 70
    n        = len(y_true)

    lines = [
        sep,
        "  SEISMIC EVENT CLASSIFICATION — BLIND TEST REPORT",
        f"  Blind test size : {blind_size*100:.0f}% ({n} event - aggregated)",
        f"  Generated       : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Classes         : {list(class_names)}",
        sep, "",
    ]

    for model_name, y_pred, cv_scores in [
        ("SVM-RBF",  svm_pred,  svm_cv_scores),
        ("XGBoost",  xgb_pred,  xgb_cv_scores),
    ]:
        cm        = confusion_matrix(y_true, y_pred)
        class_acc = cm.diagonal() / cm.sum(axis=1) * 100

        lines += [
            sep,
            f"  MODEL: {model_name}",
            sep, "",
            f"  Overall Accuracy  : {accuracy_score(y_true, y_pred):.4f}",
            f"  F1-macro          : {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}",
            f"  CV (train) mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
            "",
            "  Classification Report (Blind Set):",
            "  " + sep_thin,
        ]
        for ln in classification_report(
            y_true, y_pred, target_names=class_names, digits=3
        ).splitlines():
            lines.append("  " + ln)

        lines += ["", "  Confusion Matrix:", "  " + sep_thin]
        col_w = max(len(cn) for cn in class_names) + 2
        lines.append("  " + " " * (col_w + 2) + "  ".join(
            f"{cn:>{col_w}}" for cn in class_names))
        for i, row in enumerate(cm):
            lines.append(
                "  " + f"{class_names[i]:<{col_w}}| "
                + "  ".join(f"{v:>{col_w}d}" for v in row)
            )
        lines += ["", "  Per-Class Accuracy:", "  " + sep_thin]
        for cn, acc in zip(class_names, class_acc):
            lines.append(f"    {cn:<20s}: {acc:.2f}%")
        lines.append("")

    lines += [sep, "  END OF BLIND TEST REPORT", sep]

    report_path = os.path.join(output_dir, "blind_test_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"   Report: {report_path}")


def plot_blind_test_results(y_true, svm_pred, xgb_pred,
                             svm_prob, xgb_prob,
                             class_names, output_dir):
    """
    Menghasilkan 4 plot blind test:
      1. Confusion Matrix SVM
      2. Confusion Matrix XGBoost
      3. ROC Curve per kelas — SVM  
      4. ROC Curve per kelas — XGBoost
      5. Bar chart perbandingan F1 per kelas (SVM vs XGBoost)
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Confusion Matrix ──────────────────────────────────────────────
    for name, y_pred in [("SVM", svm_pred), ("XGBoost", xgb_pred)]:
        plot_confusion_matrix(
            y_true, y_pred, class_names,
            title=f"Blind Test — Confusion Matrix {name}",
            save_path=os.path.join(output_dir, f"blind_cm_{name}.png"),
        )

    # ── ROC Curve ─────────────────────────────────────────────────────
    for name, y_score in [("SVM", svm_prob), ("XGBoost", xgb_prob)]:
        plot_roc_curve(
            y_true, y_score, class_names,
            title=f"Blind Test — ROC Curve {name}",
            save_path=os.path.join(output_dir, f"blind_roc_{name}.png"),
        )

    # ── F1 per kelas — SVM vs XGBoost ────────────────────────────────
    _, _, svm_f1, _ = precision_recall_fscore_support(
        y_true, svm_pred, average=None, zero_division=0)
    _, _, xgb_f1, _ = precision_recall_fscore_support(
        y_true, xgb_pred, average=None, zero_division=0)

    n_cls  = len(class_names)
    x      = np.arange(n_cls)
    width  = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width/2, svm_f1, width,
                label="SVM", color="#4472C4", zorder=3)
    b2 = ax.bar(x + width/2, xgb_f1, width,
                label="XGBoost", color="#ED7D31", zorder=3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_ylabel("F1-Score", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("Blind Test — F1-Score per Kelas (SVM vs XGBoost)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(output_dir, "blind_f1_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")


def run_blind_test(output_csv, model_output, output_plots,
                   blind_size=0.15, random_state=42):
    """
    MODIFIED: Works with event-level data.
    """
    print()
    print("=" * 60)
    print("TAHAP 5: BLIND TEST (EVENT-LEVEL)")
    print("=" * 60)

    blind_dir = os.path.join(output_plots, "blind_test")
    os.makedirs(blind_dir, exist_ok=True)

    model_path = os.path.join(model_output, "seismic_models.joblib")
    if not os.path.exists(model_path):
        print(f"  [ERROR] Model tidak ditemukan: {model_path}")
        sys.exit(1)

    saved = joblib.load(model_path)
    le = saved["label_encoder"]
    feature_cols = saved["feature_cols"]
    svm_best = saved["svm_best"]
    xgb_best = saved["xgb_best"]
    class_names = le.classes_

    df = pd.read_csv(output_csv).dropna(axis=1, how='all').dropna()
    X_all = df[feature_cols].copy()
    y_all = le.transform(df["Label"])

    # Split off a blind set from the full event-level data
    _, X_blind, _, y_blind = train_test_split(
        X_all, y_all, test_size=blind_size, random_state=random_state, stratify=y_all
    )

    print(f"  Model         : {model_path}")
    print(f"  Total data    : {len(df)} event")
    print(f"  Blind set     : {len(X_blind)} event ({blind_size*100:.0f}%, seed={random_state})")
    print()

    svm_pred = svm_best.predict(X_blind)
    svm_prob = svm_best.predict_proba(X_blind)
    xgb_pred = xgb_best.predict(X_blind)
    xgb_prob = xgb_best.predict_proba(X_blind)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    svm_cv = cross_val_score(svm_best, X_all, y_all, cv=cv, scoring="accuracy")
    xgb_cv = cross_val_score(xgb_best, X_all, y_all, cv=cv, scoring="accuracy")

    results = {}
    for name, cv_scores, y_pred_curr in [("SVM", svm_cv, svm_pred), ("XGBoost", xgb_cv, xgb_pred)]:
        acc = accuracy_score(y_blind, y_pred_curr)
        f1 = f1_score(y_blind, y_pred_curr, average="macro", zero_division=0)
        results[name] = {"accuracy": acc, "f1_macro": f1}
        print(f"  {name} Accuracy: {acc:.4f}, F1-macro: {f1:.4f}")

    plot_blind_test_results(y_blind, svm_pred, xgb_pred, svm_prob, xgb_prob, class_names, blind_dir)
    save_blind_test_report(y_blind, svm_pred, xgb_pred, class_names, svm_cv, xgb_cv, blind_size, blind_dir)

    print(f"\n✅ Blind test selesai. Output: {blind_dir}")
    return results

# ===========================================================================
# TAHAP 6 — BLIND TEST DATA BARU (EXTERNAL)
# ===========================================================================

def run_blind_test_new_data(
        pred_input,
        model_output,
        output_plots,
        station_coords,
        has_labels=False,
        already_cut=True,
        random_state=42,
):
    """
    Blind test menggunakan data .mseed BARU yang belum pernah dilihat model.

    Dua mode berdasarkan has_labels:
    ─────────────────────────────────────────────────────────
    has_labels=False (Unlabeled Blind):
        Data berada di satu flat folder tanpa subfolder label.
        Output: CSV prediksi + bar chart distribusi prediksi.
        Tidak ada metrik akurasi karena ground truth tidak diketahui.

    has_labels=True (Labeled Blind):
        Data berada di subfolder berlabel (sama seperti data training).
        Struktur: pred_input/Multiphase/*.mseed, pred_input/VTB/*.mseed, dst.
        Output: CSV prediksi + confusion matrix + ROC + F1 chart + report.
        Karena label diketahui, metrik evaluasi lengkap bisa dihitung.

    Parameter
    ─────────
    pred_input     : str   — Folder .mseed (flat atau berlabel subfolder).
    model_output   : str   — Folder berisi seismic_models.joblib.
    output_plots   : str   — Folder output (subfolder blind_new/ dibuat otomatis).
    station_coords : dict  — Koordinat stasiun {kode: (lat, lon)}.
    has_labels     : bool  — True jika data baru punya subfolder label.
    already_cut    : bool  — True jika data sudah dipotong per event.
    random_state   : int   — Seed untuk reproducibility.

    Output Files
    ─────────────
    blind_new/
    ├── blind_new_predictions.csv          ← selalu dihasilkan
    ├── blind_new_distribution.png         ← distribusi prediksi (unlabeled)
    ├── blind_new_cm_SVM.png               ← hanya jika has_labels=True
    ├── blind_new_cm_XGBoost.png           ← hanya jika has_labels=True
    ├── blind_new_roc_SVM.png              ← hanya jika has_labels=True
    ├── blind_new_roc_XGBoost.png          ← hanya jika has_labels=True
    ├── blind_new_f1_comparison.png        ← hanya jika has_labels=True
    └── blind_new_report.txt               ← hanya jika has_labels=True
    """
    import tempfile

    print()
    print("=" * 60)
    print("TAHAP 6: BLIND TEST — DATA BARU")
    print("=" * 60)
    print(f"  Input data   : {pred_input}")
    print(f"  Mode         : {'Labeled (evaluasi penuh)' if has_labels else 'Unlabeled (prediksi saja)'}")
    print(f"  already_cut  : {already_cut}")
    print()

    blind_dir = os.path.join(output_plots, "blind_new")
    os.makedirs(blind_dir, exist_ok=True)

    # ── 1. Load model ─────────────────────────────────────────────────
    model_path = os.path.join(model_output, "seismic_models.joblib")
    if not os.path.exists(model_path):
        print(f"  [ERROR] Model tidak ditemukan: {model_path}")
        sys.exit(1)

    saved       = joblib.load(model_path)
    le          = saved["label_encoder"]
    feature_cols = saved["feature_cols"]
    svm_best    = saved["svm_best"]
    xgb_best    = saved["xgb_best"]
    class_names = le.classes_

    print(f"  Model loaded  : {model_path}")
    print(f"  Kelas         : {list(class_names)}")
    print()

    # ── 2. Ekstraksi fitur data baru ──────────────────────────────────
    # Gunakan file CSV sementara di blind_dir
    tmp_csv = os.path.join(blind_dir, "_tmp_blind_new_features.csv")

    if has_labels:
        # Data berlabel → pakai run_feature_extraction() biasa
        # (subfolder = nama kelas, sama seperti training)
        df_feat = run_feature_extraction(
            data_dir       = pred_input,
            output_csv     = tmp_csv,
            station_coords = station_coords,
            valid_labels   = list(class_names),
        )
        y_true_str = df_feat["Label"].values

    else:
        # Data tidak berlabel → pakai run_feature_extraction_predict()
        df_feat = run_feature_extraction_predict(
            data_dir      = pred_input,
            output_csv    = tmp_csv,
            station_coords= station_coords,
            already_cut   = already_cut,
        )
        y_true_str = None

    if df_feat.empty:
        print("  [ERROR] Ekstraksi fitur gagal, tidak ada data.")
        sys.exit(1)

    # Align kolom dengan feature_cols model
    # (hindari mismatch jika ada kolom Event/Label)
    X_new = df_feat.reindex(columns=feature_cols, fill_value=0.0)
    print(f"  Fitur diekstrak: {len(X_new)} baris dari {X_new.shape[1]} fitur")
    print()

    # ── 3. Prediksi ───────────────────────────────────────────────────
    svm_pred  = svm_best.predict(X_new)
    svm_prob  = svm_best.predict_proba(X_new)
    xgb_pred  = xgb_best.predict(X_new)
    xgb_prob  = xgb_best.predict_proba(X_new)

    svm_label = le.inverse_transform(svm_pred)
    xgb_label = le.inverse_transform(xgb_pred)

    # Confidence = probabilitas kelas prediksi tertinggi
    svm_conf  = svm_prob.max(axis=1)
    xgb_conf  = xgb_prob.max(axis=1)

    # ── 4. Simpan CSV prediksi ────────────────────────────────────────
    out_df = df_feat[["Event"]].copy() if "Event" in df_feat.columns \
             else pd.DataFrame({"Event": [f"row_{i}" for i in range(len(X_new))]})

    if has_labels:
        out_df["True_Label"]      = y_true_str

    out_df["SVM_Pred"]        = svm_label
    out_df["SVM_Confidence"]  = svm_conf.round(4)
    out_df["XGB_Pred"]        = xgb_label
    out_df["XGB_Confidence"]  = xgb_conf.round(4)
    out_df["Agreement"]       = (svm_label == xgb_label)

    csv_out = os.path.join(blind_dir, "blind_new_predictions.csv")
    out_df.to_csv(csv_out, index=False)
    print(f"  ✅ Prediksi disimpan: {csv_out}")

    # ── 5. Tampilkan ringkasan prediksi ───────────────────────────────
    print()
    print("  Distribusi Prediksi:")
    print("  " + "-" * 35)
    for cls in class_names:
        n_svm = (svm_label == cls).sum()
        n_xgb = (xgb_label == cls).sum()
        print(f"  {cls:<15}: SVM={n_svm:4d}  XGBoost={n_xgb:4d}")
    agree_pct = out_df["Agreement"].mean() * 100
    print(f"\n  Model agreement: {agree_pct:.1f}%")
    print()

    # ── 6. Plot distribusi prediksi (untuk unlabeled) ─────────────────
    _plot_prediction_distribution(
        svm_label, xgb_label, class_names,
        save_path=os.path.join(blind_dir, "blind_new_distribution.png")
    )

    # ── 7. Evaluasi lengkap (jika has_labels=True) ────────────────────
    if has_labels:
        y_true_enc = le.transform(y_true_str)
        event_ids_new = df_feat["Event"].values

        print("  " + "=" * 45)
        print("  EVALUASI BLIND TEST — DATA BERLABEL [Event Level]")
        print("  " + "=" * 45)

        # Data is already at event level, no aggregation needed
        y_true_ev = y_true_enc
        svm_pred_ev = svm_pred
        xgb_pred_ev = xgb_pred
        svm_prob_ev = svm_prob
        xgb_prob_ev = xgb_prob

        results = {}
        for name, y_pred_ev_curr in [("SVM", svm_pred_ev), ("XGBoost", xgb_pred_ev)]:
            acc = accuracy_score(y_true_ev, y_pred_ev_curr)
            f1  = f1_score(y_true_ev, y_pred_ev_curr, average="macro", zero_division=0)
            results[name] = {"accuracy": acc, "f1_macro": f1}

            print(f"\n  {name} [Event Level]")
            print(f"  Accuracy : {acc:.4f}  |  F1-macro : {f1:.4f}")
            print(classification_report(
                y_true_ev, y_pred_ev_curr, target_names=class_names, digits=3))

        # Plot confusion matrix, ROC, F1 comparison
        plot_blind_test_results(
            y_true_ev, svm_pred_ev, xgb_pred_ev,
            svm_prob_ev, xgb_prob_ev, class_names,
            output_dir=blind_dir,
        )
        # Rename agar tidak timpa file dari run_blind_test()
        for old, new in [
            ("blind_cm_SVM.png",          "blind_new_cm_SVM.png"),
            ("blind_cm_XGBoost.png",      "blind_new_cm_XGBoost.png"),
            ("blind_roc_SVM.png",         "blind_new_roc_SVM.png"),
            ("blind_roc_XGBoost.png",     "blind_new_roc_XGBoost.png"),
            ("blind_f1_comparison.png",   "blind_new_f1_comparison.png"),
        ]:
            old_path = os.path.join(blind_dir, old)
            new_path = os.path.join(blind_dir, new)
            if os.path.exists(old_path):
                os.rename(old_path, new_path)

        # Report teks
        _save_blind_new_report(
            y_true_ev, svm_pred_ev, xgb_pred_ev,
            class_names, blind_dir,
        )

    # Hapus CSV fitur sementara
    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    print(f"\n✅ Blind test data baru selesai. Output: {blind_dir}")
    return out_df


# ── Helper: plot distribusi prediksi ─────────────────────────────────────────
def _plot_prediction_distribution(svm_label, xgb_label, class_names,
                                   save_path):
    n_cls = len(class_names)
    x     = np.arange(n_cls)
    width = 0.35

    svm_counts = [(svm_label == c).sum() for c in class_names]
    xgb_counts = [(xgb_label == c).sum() for c in class_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width/2, svm_counts, width,
                label="SVM", color="#4472C4", zorder=3)
    b2 = ax.bar(x + width/2, xgb_counts, width,
                label="XGBoost", color="#ED7D31", zorder=3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{int(h)}",
                    xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_ylabel("Jumlah Event Terprediksi", fontsize=11)
    ax.set_title("Blind Test Data Baru — Distribusi Prediksi (SVM vs XGBoost)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {save_path}")


# ── Helper: simpan laporan teks ───────────────────────────────────────────────
def _save_blind_new_report(y_true, svm_pred, xgb_pred, class_names, output_dir):
    sep = "=" * 70
    lines = [
        sep,
        "  BLIND TEST REPORT — DATA BARU (LABELED)",
        f"  Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sep, "",
    ]
    for name, y_pred in [("SVM-RBF", svm_pred), ("XGBoost", xgb_pred)]:
        lines += [
            sep, f"  MODEL: {name}", sep, "",
            f"  Accuracy : {accuracy_score(y_true, y_pred):.4f}",
            f"  F1-macro : {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}",
            "",
            "  Classification Report:",
        ]
        for ln in classification_report(
            y_true, y_pred, target_names=class_names, digits=3
        ).splitlines():
            lines.append("  " + ln)
        lines.append("")

    path = os.path.join(output_dir, "blind_new_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"   Report: {path}")

# ===========================================================================
# TAHAP 7 — BLIND TEST DATA BARU — SEMUA SPLIT (LOOP OTOMATIS)
# ===========================================================================

def run_blind_new_all(
        pred_input,
        base_model_output,
        base_output_plots,
        station_coords,
        has_labels=False,
        already_cut=True,
        random_state=42,
):
    """
    Loop otomatis blind test data baru untuk SEMUA subfolder split
    yang ditemukan di dalam base_model_output.

    Subfolder yang valid harus:
      - Berisi file seismic_models.joblib
      - Namanya mengandung kata "split" (misal: split_60_40_no_fk)

    Alur
    ----
    1. Scan semua subfolder di base_model_output.
    2. Filter subfolder yang punya seismic_models.joblib.
    3. Untuk setiap split, panggil run_blind_test_new_data().
    4. Kumpulkan semua metrik dan cetak tabel perbandingan akhir.
    5. Simpan tabel perbandingan ke CSV dan PNG.

    Parameter
    ---------
    pred_input        : str   — Folder .mseed (flat atau berlabel).
    base_model_output : str   — Folder induk berisi subfolder split.
    base_output_plots : str   — Folder induk output plot.
    station_coords    : dict  — Koordinat stasiun {kode: (lat, lon)}.
    has_labels        : bool  — True jika data baru punya subfolder label.
    already_cut       : bool  — True jika data sudah dipotong per event.
    random_state      : int   — Seed reproducibility.

    Output Files
    ------------
    blind_new/
    ├── <split_tag>/               ← satu subfolder per split
    │   ├── blind_new_predictions.csv
    │   ├── blind_new_distribution.png
    │   ├── blind_new_cm_SVM.png       (jika has_labels)
    │   ├── blind_new_cm_XGBoost.png   (jika has_labels)
    │   ├── blind_new_roc_SVM.png      (jika has_labels)
    │   ├── blind_new_roc_XGBoost.png  (jika has_labels)
    │   ├── blind_new_f1_comparison.png(jika has_labels)
    │   └── blind_new_report.txt       (jika has_labels)
    ├── blind_all_summary.csv          ← ringkasan semua split
    └── blind_all_comparison.png       ← bar chart perbandingan
    """
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     BLIND TEST DATA BARU — SEMUA SPLIT          ║")
    print("╚══════════════════════════════════════════════════╝")
    print(f"  Base model dir : {base_model_output}")
    print(f"  Input data     : {pred_input}")
    print(f"  Mode           : {'Labeled' if has_labels else 'Unlabeled'}")
    print()

    # ── 1. Scan subfolder yang punya seismic_models.joblib ────────────
    if not os.path.isdir(base_model_output):
        print(f"  [ERROR] Folder tidak ditemukan: {base_model_output}")
        sys.exit(1)

    valid_splits = []
    for sub in sorted(os.listdir(base_model_output)):
        sub_path   = os.path.join(base_model_output, sub)
        model_file = os.path.join(sub_path, "seismic_models.joblib")
        if os.path.isdir(sub_path) and os.path.exists(model_file):
            valid_splits.append((sub, sub_path))

    if not valid_splits:
        print(f"  [ERROR] Tidak ada subfolder dengan seismic_models.joblib "
              f"di: {base_model_output}")
        print("  Pastikan struktur folder:")
        print("    base_model_output/")
        print("    ├── split_60_40_no_fk/seismic_models.joblib")
        print("    ├── split_70_30_no_fk/seismic_models.joblib")
        print("    └── ...")
        sys.exit(1)

    print(f"  Split ditemukan ({len(valid_splits)}):")
    for tag, path in valid_splits:
        print(f"    ✔ {tag}")
    print()

    blind_root = os.path.join(base_output_plots, "blind_new")
    os.makedirs(blind_root, exist_ok=True)

    # ── 2. Loop tiap split ────────────────────────────────────────────
    all_summary = []

    for split_tag, model_dir in valid_splits:
        print()
        print("─" * 60)
        print(f"  SPLIT: {split_tag}")
        print("─" * 60)

        split_plot_dir = os.path.join(blind_root, split_tag)
        os.makedirs(split_plot_dir, exist_ok=True)

        # Patch: override output_plots agar run_blind_test_new_data()
        # menyimpan ke subfolder split yang benar
        try:
            out_df = _run_blind_single(
                pred_input     = pred_input,
                model_dir      = model_dir,
                split_plot_dir = split_plot_dir,
                station_coords = station_coords,
                has_labels     = has_labels,
                already_cut    = already_cut,
                random_state   = random_state,
            )
        except SystemExit:
            print(f"  [SKIP] {split_tag} gagal, lanjut ke split berikutnya.")
            continue

        # Kumpulkan metrik ringkasan
        summary_row = {"Split": split_tag}
        if has_labels and out_df is not None:
            # Baca metrik dari CSV prediksi
            summary_row["N_Samples"]      = len(out_df)
            summary_row["Agreement_%"]    = round(
                out_df["Agreement"].mean() * 100, 2)

            # Hitung akurasi dari kolom True_Label vs prediksi
            if "True_Label" in out_df.columns:
                svm_acc = (
                    out_df["True_Label"] == out_df["SVM_Pred"]
                ).mean()
                xgb_acc = (
                    out_df["True_Label"] == out_df["XGB_Pred"]
                ).mean()
                summary_row["SVM_Accuracy"]  = round(svm_acc, 4)
                summary_row["XGB_Accuracy"]  = round(xgb_acc, 4)
                summary_row["SVM_Conf_Mean"] = round(
                    out_df["SVM_Confidence"].mean(), 4)
                summary_row["XGB_Conf_Mean"] = round(
                    out_df["XGB_Confidence"].mean(), 4)
        else:
            if out_df is not None:
                summary_row["N_Samples"]   = len(out_df)
                summary_row["Agreement_%"] = round(
                    out_df["Agreement"].mean() * 100, 2)
                summary_row["SVM_Conf_Mean"] = round(
                    out_df["SVM_Confidence"].mean(), 4)
                summary_row["XGB_Conf_Mean"] = round(
                    out_df["XGB_Confidence"].mean(), 4)

        all_summary.append(summary_row)

    # ── 3. Tabel ringkasan semua split ────────────────────────────────
    if not all_summary:
        print("\n  [WARN] Tidak ada split yang berhasil diproses.")
        return

    df_summary = pd.DataFrame(all_summary)

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║        RINGKASAN BLIND TEST — SEMUA SPLIT       ║")
    print("╚══════════════════════════════════════════════════╝")
    print(df_summary.to_string(index=False))
    print()

    summary_csv = os.path.join(blind_root, "blind_all_summary.csv")
    df_summary.to_csv(summary_csv, index=False)
    print(f"  ✅ Summary CSV: {summary_csv}")

    # ── 4. Bar chart perbandingan antar split ─────────────────────────
    _plot_blind_all_comparison(df_summary, has_labels, blind_root)

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║          ✅ BLIND ALL SELESAI                    ║")
    print("╚══════════════════════════════════════════════════╝")
    return df_summary


# ── Helper: jalankan satu split (refactor dari run_blind_test_new_data) ───────
def _run_blind_single(pred_input, model_dir, split_plot_dir,
                      station_coords, has_labels, already_cut, random_state):
    """
    Versi internal run_blind_test_new_data() yang menerima path
    model_dir dan split_plot_dir secara eksplisit (bukan dibangun
    dari argumen induk). Dipakai oleh run_blind_new_all() agar
    setiap split menyimpan ke subfoldernya masing-masing.
    """
    import tempfile

    os.makedirs(split_plot_dir, exist_ok=True)

    # Load model
    model_path = os.path.join(model_dir, "seismic_models.joblib")
    saved        = joblib.load(model_path)
    le           = saved["label_encoder"]
    feature_cols = saved["feature_cols"]
    svm_best     = saved["svm_best"]
    xgb_best     = saved["xgb_best"]
    class_names  = le.classes_

    print(f"  Model   : {model_path}")
    print(f"  Kelas   : {list(class_names)}")

    # Ekstraksi fitur
    tmp_csv = os.path.join(split_plot_dir, "_tmp_features.csv")

    if has_labels:
        df_feat = run_feature_extraction(
            data_dir       = pred_input,
            output_csv     = tmp_csv,
            station_coords = station_coords,
            valid_labels   = list(class_names),
        )
        y_true_str = df_feat["Label"].values if not df_feat.empty else None
    else:
        df_feat    = run_feature_extraction_predict(
            data_dir       = pred_input,
            output_csv     = tmp_csv,
            station_coords = station_coords,
            already_cut    = already_cut,
        )
        y_true_str = None

    if df_feat.empty:
        print(f"  [SKIP] Ekstraksi fitur gagal untuk split ini.")
        if os.path.exists(tmp_csv):
            os.remove(tmp_csv)
        return None

    X_new = df_feat.reindex(columns=feature_cols, fill_value=0.0)

    # Prediksi
    svm_pred = svm_best.predict(X_new)
    svm_prob = svm_best.predict_proba(X_new)
    xgb_pred = xgb_best.predict(X_new)
    xgb_prob = xgb_best.predict_proba(X_new)

    svm_label = le.inverse_transform(svm_pred)
    xgb_label = le.inverse_transform(xgb_pred)
    svm_conf  = svm_prob.max(axis=1)
    xgb_conf  = xgb_prob.max(axis=1)

    # Susun output DataFrame
    out_df = df_feat[["Event"]].copy() if "Event" in df_feat.columns \
             else pd.DataFrame({"Event": [f"row_{i}" for i in range(len(X_new))]})
    if has_labels:
        out_df["True_Label"]     = y_true_str
    out_df["SVM_Pred"]       = svm_label
    out_df["SVM_Confidence"] = svm_conf.round(4)
    out_df["XGB_Pred"]       = xgb_label
    out_df["XGB_Confidence"] = xgb_conf.round(4)
    out_df["Agreement"]      = (svm_label == xgb_label)

    csv_out = os.path.join(split_plot_dir, "blind_new_predictions.csv")
    out_df.to_csv(csv_out, index=False)
    print(f"  Prediksi disimpan : {csv_out}")

    # Distribusi prediksi
    _plot_prediction_distribution(
        svm_label, xgb_label, class_names,
        save_path=os.path.join(split_plot_dir, "blind_new_distribution.png"),
    )

    # Evaluasi jika berlabel
    if has_labels and y_true_str is not None:
        y_true_enc = le.transform(y_true_str)

        for name, y_pred in [("SVM", svm_pred), ("XGBoost", xgb_pred)]:
            acc = accuracy_score(y_true_enc, y_pred)
            f1  = f1_score(y_true_enc, y_pred, average="macro", zero_division=0)
            print(f"  {name}: Accuracy={acc:.4f}  F1-macro={f1:.4f}")

        plot_blind_test_results(
            y_true_enc, svm_pred, xgb_pred,
            svm_prob, xgb_prob, class_names,
            output_dir=split_plot_dir,
        )
        # Rename agar nama file konsisten dengan blind_new_*
        for old, new in [
            ("blind_cm_SVM.png",        "blind_new_cm_SVM.png"),
            ("blind_cm_XGBoost.png",    "blind_new_cm_XGBoost.png"),
            ("blind_roc_SVM.png",       "blind_new_roc_SVM.png"),
            ("blind_roc_XGBoost.png",   "blind_new_roc_XGBoost.png"),
            ("blind_f1_comparison.png", "blind_new_f1_comparison.png"),
        ]:
            p_old = os.path.join(split_plot_dir, old)
            p_new = os.path.join(split_plot_dir, new)
            if os.path.exists(p_old):
                os.rename(p_old, p_new)

        _save_blind_new_report(
            y_true_enc, svm_pred, xgb_pred,
            class_names, split_plot_dir,
        )

    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    return out_df


# ── Helper: bar chart perbandingan semua split ────────────────────────────────
def _plot_blind_all_comparison(df_summary, has_labels, output_dir):
    """Bar chart SVM Accuracy vs XGBoost Accuracy per split."""
    if "SVM_Accuracy" not in df_summary.columns:
        # Unlabeled: plot agreement & confidence saja
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        splits = df_summary["Split"].tolist()
        x      = np.arange(len(splits))

        axes[0].bar(x, df_summary["Agreement_%"], color="#4472C4", zorder=3)
        axes[0].set_xticks(x); axes[0].set_xticklabels(splits, rotation=20, ha="right")
        axes[0].set_ylabel("Agreement (%)"); axes[0].set_ylim(0, 105)
        axes[0].set_title("Model Agreement per Split"); axes[0].grid(True, alpha=0.3, axis="y")

        width = 0.35
        axes[1].bar(x - width/2, df_summary["SVM_Conf_Mean"],  width, label="SVM",     color="#4472C4")
        axes[1].bar(x + width/2, df_summary["XGB_Conf_Mean"],  width, label="XGBoost", color="#ED7D31")
        axes[1].set_xticks(x); axes[1].set_xticklabels(splits, rotation=20, ha="right")
        axes[1].set_ylabel("Mean Confidence"); axes[1].set_ylim(0, 1.1)
        axes[1].set_title("Mean Confidence per Split"); axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis="y")

        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.suptitle("Blind Test Data Baru — Perbandingan Semua Split",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(output_dir, "blind_all_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Plot: {path}")
        return

    # Labeled: accuracy + confidence
    splits = df_summary["Split"].tolist()
    x      = np.arange(len(splits))
    width  = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Accuracy
    b1 = axes[0].bar(x - width/2, df_summary["SVM_Accuracy"],
                     width, label="SVM", color="#4472C4", zorder=3)
    b2 = axes[0].bar(x + width/2, df_summary["XGB_Accuracy"],
                     width, label="XGBoost", color="#ED7D31", zorder=3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.3f}",
                         xy=(bar.get_x() + bar.get_width()/2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("Accuracy"); axes[0].set_ylim(0, 1.15)
    axes[0].set_title("Blind Test Accuracy per Split")
    axes[0].legend(); axes[0].grid(True, alpha=0.3, axis="y")

    # Panel 2: Mean Confidence
    axes[1].bar(x - width/2, df_summary["SVM_Conf_Mean"],
                width, label="SVM", color="#4472C4", zorder=3)
    axes[1].bar(x + width/2, df_summary["XGB_Conf_Mean"],
                width, label="XGBoost", color="#ED7D31", zorder=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(splits, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylabel("Mean Confidence"); axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Mean Prediction Confidence per Split")
    axes[1].legend(); axes[1].grid(True, alpha=0.3, axis="y")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Blind Test Data Baru — Perbandingan Semua Split",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "blind_all_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot: {path}")


# ===========================================================================
# TEST PERFORMANCE CURVE — PERFORMA MODEL PADA DATA TESTING
# ===========================================================================
def plot_test_performance_curve(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    model_name,
    output_dir,
    random_state=42,
    n_points=10,
):
    """
    Membuat kurva performa terhadap data testing yang BENAR-BENAR HOLD-OUT.

    Untuk setiap ukuran training:
      1. Mengambil subset stratified dari TRAINING SET saja.
      2. Melatih ulang estimator terbaik.
      3. Menghitung F1-macro pada subset training.
      4. Menghitung F1-macro pada FIXED HOLD-OUT TEST SET.
      5. Menghitung Train-Test Gap = Training F1-macro - Testing F1-macro.

    Output:
      - *_test_performance_curve.png
      - *_test_performance_curve.csv

    Catatan:
      Train-Test Gap digunakan sebagai ukuran deskriptif perbedaan performa
      model pada data yang digunakan untuk pembelajaran dan data hold-out.
      Gap bukan merupakan validation gap dari cross-validation.
    """

    os.makedirs(output_dir, exist_ok=True)

    X_train = X_train.reset_index(drop=True)
    y_train = np.asarray(y_train)
    X_test = X_test.reset_index(drop=True)
    y_test = np.asarray(y_test)

    n_train = len(X_train)

    # Ukuran training bertahap.
    # Dimulai dari 20% agar SMOTE tetap memiliki cukup anggota kelas minoritas.
    fractions = np.linspace(0.20, 1.00, n_points)
    sizes = np.unique(
        np.maximum(1, np.round(fractions * n_train).astype(int))
    )

    rows = []

    print(f"\n  Menghitung Test Performance Curve untuk {model_name}...")
    print(f"  Training events : {n_train}")
    print(f"  Testing events  : {len(X_test)}")

    for i, n in enumerate(sizes):
        try:
            # Stratified subsampling dari TRAINING SET saja.
            if n < n_train:
                X_sub, _, y_sub, _ = train_test_split(
                    X_train,
                    y_train,
                    train_size=int(n),
                    random_state=random_state + i,
                    stratify=y_train,
                )
            else:
                X_sub = X_train
                y_sub = y_train

            # Clone model terbaik agar setiap ukuran training dilatih
            # dari kondisi awal yang sama.
            fitted_model = clone(model)
            fitted_model.fit(X_sub, y_sub)

            pred_train = fitted_model.predict(X_sub)
            pred_test = fitted_model.predict(X_test)

            train_f1 = f1_score(
                y_sub,
                pred_train,
                average="macro",
                zero_division=0,
            )
            test_f1 = f1_score(
                y_test,
                pred_test,
                average="macro",
                zero_division=0,
            )

            train_acc = accuracy_score(y_sub, pred_train)
            test_acc = accuracy_score(y_test, pred_test)

            # GAP: selisih performa training terhadap fixed hold-out testing.
            train_test_gap = train_f1 - test_f1

            rows.append({
                "Training_Samples": int(n),
                "Training_Fraction": float(n / n_train),
                "Training_F1_macro": float(train_f1),
                "Testing_F1_macro": float(test_f1),
                "Train_Test_Gap": float(train_test_gap),
                "Training_Accuracy": float(train_acc),
                "Testing_Accuracy": float(test_acc),
            })

            print(
                f"    {model_name:<8} | "
                f"n={n:>3} | "
                f"Train F1={train_f1:.4f} | "
                f"Test F1={test_f1:.4f} | "
                f"Gap={train_test_gap:.4f}"
            )

        except Exception as e:
            print(
                f"  [WARN] Test curve gagal pada n={n} "
                f"untuk {model_name}: {e}"
            )

    if not rows:
        print(
            f"  [WARN] Tidak ada titik kurva yang berhasil "
            f"untuk {model_name}."
        )
        return None

    result_df = pd.DataFrame(rows)

    safe_name = model_name.lower().replace("-", "_").replace(" ", "_")

    csv_path = os.path.join(
        output_dir,
        f"{safe_name}_test_performance_curve.csv"
    )
    png_path = os.path.join(
        output_dir,
        f"{safe_name}_test_performance_curve.png"
    )

    # ==========================================================
    # NILAI GAP YANG DILAPORKAN
    # ==========================================================
    # Hanya GAP pada titik training terakhir (100% training data)
    # yang digunakan sebagai nilai gap utama.
    # Gap pada setiap titik tetap disimpan di CSV dan diplot pada
    # panel kanan untuk menunjukkan perubahan gap sepanjang kurva.
    gap_values = result_df["Train_Test_Gap"].to_numpy()
    final_gap = float(gap_values[-1])

    # Simpan CSV setelah kolom gap tersedia.
    result_df.to_csv(csv_path, index=False)

    # ==========================================================
    # FIGURE — 2 PANEL, seperti contoh:
    # kiri = Test Performance Curve
    # kanan = Train-Test Generalization Gap
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(16, 6),
        dpi=300
    )

    # ----------------------------------------------------------
    # PANEL KIRI: Training vs Testing F1-macro
    # ----------------------------------------------------------
    ax1.plot(
        result_df["Training_Samples"],
        result_df["Training_F1_macro"],
        "o-",
        linewidth=2,
        markersize=5,
        label="Training F1-macro",
    )

    ax1.plot(
        result_df["Training_Samples"],
        result_df["Testing_F1_macro"],
        "s-",
        linewidth=2,
        markersize=5,
        label="Testing F1-macro",
    )

    ax1.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax1.set_ylabel("F1-macro Score", fontsize=11)
    ax1.set_title(
        f"{model_name} — Test Performance Curve",
        fontsize=13,
        fontweight="bold",
    )
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.30)
    ax1.legend(fontsize=10)

    # Anotasi NILAI GAP utama.
    # Yang ditampilkan adalah gap pada titik training terakhir (100%).
    gap_text = f"Gap: {final_gap:.3f}"

    ax1.annotate(
        gap_text,
        xy=(
            result_df["Training_Samples"].iloc[-1],
            (
                result_df["Training_F1_macro"].iloc[-1]
                + result_df["Testing_F1_macro"].iloc[-1]
            ) / 2,
        ),
        xytext=(-145, -35),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="lightyellow",
            edgecolor="gray",
        ),
    )

    # ----------------------------------------------------------
    # PANEL KANAN: Train-Test Gap
    # ----------------------------------------------------------
    ax2.plot(
        result_df["Training_Samples"],
        result_df["Train_Test_Gap"],
        "s-",
        linewidth=2,
        markersize=5,
        label="Train-Test Gap",
    )

    # Garis referensi visual, bukan batas diagnosis formal.
    ax2.axhline(
        y=0.05,
        linestyle="--",
        alpha=0.70,
        label="Reference 0.05",
    )

    ax2.fill_between(
        result_df["Training_Samples"],
        0,
        result_df["Train_Test_Gap"],
        alpha=0.10,
    )

    ax2.set_xlabel("Jumlah Sampel Training", fontsize=11)
    ax2.set_ylabel("Train-Test Gap (F1-macro)", fontsize=11)
    ax2.set_title(
        f"{model_name} — Generalization Gap",
        fontsize=13,
        fontweight="bold",
    )
    ax2.grid(True, alpha=0.30)
    ax2.legend(fontsize=10)

    # Anotasi nilai gap pada panel kanan.
    # Menggunakan gap pada titik training terakhir (100%).
    ax2.annotate(
        f"Gap = {final_gap:.3f}",
        xy=(
            result_df["Training_Samples"].iloc[-1],
            final_gap,
        ),
        xytext=(-120, 15),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="lightyellow",
            edgecolor="gray",
        ),
    )

    plt.tight_layout()

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close()

    print(f"  CSV  : {csv_path}")
    print(f"  Plot : {png_path}")
    print(f"  Train-Test F1 gap : {final_gap:.4f}")

    return result_df


# ===========================================================================
# MULTI-SPLIT LOOP — Melatih & mengevaluasi 4 skenario split sekaligus
# ===========================================================================

SPLIT_SCENARIOS = [0.4, 0.3, 0.2, 0.1]   # test_size: 60/40, 70/30, 80/20, 90/10


def create_feature_dataset_report(output_csv, output_dir):
    """
    Membuat laporan eksplorasi untuk 14 fitur dari dataset berlabel:
    - matriks korelasi Pearson (PNG + CSV)
    - distribusi masing-masing fitur pada empat kelas (PNG)
    - ringkasan distribusi kelas (CSV + PNG)
    - statistik deskriptif fitur per kelas (CSV)
    Fungsi ini hanya menganalisis dataset; tidak mengubah data/model.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(output_csv)

    feature_cols = [
        'Mean',
        'Standard_Deviation',
        'Maximum_Amplitude',
        'Kurtosis',
        'Skewness',
        'Zero_Crossing_Rate',
        'Dominant_Frequency',
        'Spectral_Entropy',
        'RMS_Bandwidth',
        'Spectral_Centroid',
        'Spectral_Energy',
        'Back_Azimuth',
        'Slowness',
        'Beam_Power'
    ]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature report gagal; kolom fitur tidak ditemukan: {missing}")
    if "Label" not in df.columns:
        raise ValueError("Feature report gagal: kolom Label tidak ditemukan.")

    data = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    labels = df["Label"].astype(str)
    valid = data.notna().all(axis=1) & labels.notna()
    data = data.loc[valid].copy()
    labels = labels.loc[valid]
    if data.empty:
        raise ValueError("Tidak ada baris lengkap untuk membuat laporan fitur.")

    # 1. Korelasi 14 fitur
    corr = data.corr(method="pearson")
    corr.to_csv(os.path.join(output_dir, "matriks_korelasi_14_fitur.csv"))
    n = len(feature_cols)
    fig, ax = plt.subplots(figsize=(max(12, n * 0.9), max(10, n * 0.75)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=True, linewidths=0.4,
        annot_kws={"size": 8}, ax=ax,
        cbar_kws={"label": "Korelasi Pearson (r)", "shrink": 0.8},
    )
    ax.set_title("Matriks Korelasi Pearson — 14 Fitur", fontsize=14, pad=14)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "matriks_korelasi_14_fitur.png"),
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Distribusi jumlah event pada empat kelas
    counts = labels.value_counts().sort_index()
    counts.rename_axis("Kelas").reset_index(name="Jumlah_Event").to_csv(
        os.path.join(output_dir, "distribusi_jumlah_event_4_kelas.csv"), index=False
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(counts.index.astype(str), counts.values, edgecolor="black", linewidth=0.5)
    ax.set_title("Distribusi Dataset Hasil Ekstraksi pada Empat Kelas")
    ax.set_xlabel("Kelas seismik")
    ax.set_ylabel("Jumlah event")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, padding=3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "distribusi_dataset_4_kelas.png"),
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Distribusi 14 fitur per kelas (boxplot) — satu panel per fitur
    class_order = [c for c in ["Multiphase", "VTB", "Rockfall", "Regional_Earthquake"]
                   if c in labels.unique()]
    class_order += [c for c in sorted(labels.unique()) if c not in class_order]
    fig, axes = plt.subplots(4, 4, figsize=(19, 16))
    axes = axes.flatten()
    for i, feat in enumerate(feature_cols):
        vals = [data.loc[labels == cls, feat].dropna().values for cls in class_order]
        axes[i].boxplot(vals, labels=class_order, showfliers=False)
        axes[i].set_title(feat.replace("_", " "), fontsize=9)
        axes[i].tick_params(axis="x", labelrotation=35, labelsize=7)
        axes[i].grid(axis="y", alpha=0.25)
        axes[i].set_ylabel("Nilai fitur", fontsize=8)
    for i in range(len(feature_cols), len(axes)):
        axes[i].axis("off")
    fig.suptitle("Distribusi 14 Fitur pada Setiap Kelas Seismik", fontsize=15, y=1.005)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "distribusi_14_fitur_per_kelas.png"),
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 4. Statistik deskriptif per kelas
    stat_rows = []
    for cls in class_order:
        subset = data.loc[labels == cls]
        for feat in feature_cols:
            series = subset[feat].dropna()
            stat_rows.append({
                "Class": cls, "Feature": feat, "N": int(series.size),
                "Mean": float(series.mean()) if len(series) else np.nan,
                "Std": float(series.std()) if len(series) > 1 else np.nan,
                "Median": float(series.median()) if len(series) else np.nan,
                "Q1": float(series.quantile(0.25)) if len(series) else np.nan,
                "Q3": float(series.quantile(0.75)) if len(series) else np.nan,
                "Min": float(series.min()) if len(series) else np.nan,
                "Max": float(series.max()) if len(series) else np.nan,
            })
    pd.DataFrame(stat_rows).to_csv(
        os.path.join(output_dir, "statistik_14_fitur_per_kelas.csv"), index=False
    )

    print(f"[FEATURE REPORT] Analisis fitur tersimpan di: {output_dir}")
    return feature_cols


def save_model_feature_importance(model_dir, output_dir, random_state=42):
    """
    Menyimpan kontribusi fitur model terlatih:
    - XGBoost built-in gain/importance (jika tersedia)
    - permutation importance untuk SVM-RBF dan XGBoost pada held-out test set
    Catatan: permutation importance pada test adalah interpretasi model, bukan tuning.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "seismic_models.joblib")
    if not os.path.isfile(model_path):
        print(f"[WARN] Feature importance dilewati; model tidak ditemukan: {model_path}")
        return

    saved = joblib.load(model_path)
    feature_cols = saved.get("feature_cols", [])
    X_test = saved.get("X_test")
    y_test = saved.get("y_test")
    if X_test is None or y_test is None or len(X_test) == 0 or not feature_cols:
        print("[WARN] Feature importance dilewati: data test/fitur tidak tersedia.")
        return

    model_items = [
        ("SVM-RBF", saved.get("svm_best")),
        ("XGBoost", saved.get("xgb_best")),
    ]
    all_rows = []
    for model_name, model in model_items:
        if model is None:
            continue
        try:
            result = permutation_importance(
                model, X_test, y_test, scoring="f1_macro",
                n_repeats=20, random_state=random_state, n_jobs=-1,
            )
            rows = []
            for j, feature in enumerate(feature_cols):
                rows.append({
                    "Model": model_name,
                    "Feature": feature,
                    "Importance_Mean": float(result.importances_mean[j]),
                    "Importance_Std": float(result.importances_std[j]),
                    "Importance_Type": "Permutation importance; macro-F1 decrease",
                })
            frame = pd.DataFrame(rows).sort_values("Importance_Mean", ascending=False)
            frame.to_csv(
                os.path.join(output_dir, f"feature_importance_permutation_{model_name.lower().replace('-', '').replace(' ', '_')}.csv"),
                index=False,
            )
            all_rows.extend(rows)

            fig, ax = plt.subplots(figsize=(10, 7))
            plot_frame = frame.sort_values("Importance_Mean", ascending=True)
            ax.barh(
                plot_frame["Feature"], plot_frame["Importance_Mean"],
                xerr=plot_frame["Importance_Std"], capsize=2,
                edgecolor="black", linewidth=0.4,
            )
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Penurunan macro-F1 setelah permutasi")
            ax.set_title(f"Kontribusi Fitur — {model_name} (Permutation Importance)")
            ax.grid(axis="x", alpha=0.25)
            plt.tight_layout()
            fig.savefig(
                os.path.join(output_dir, f"feature_importance_permutation_{model_name.lower().replace('-', '').replace(' ', '_')}.png"),
                dpi=220, bbox_inches="tight",
            )
            plt.close(fig)
        except Exception as exc:
            print(f"[WARN] Permutation importance gagal untuk {model_name}: {exc}")

        # Native importance hanya tersedia pada model tree-based seperti XGBoost.
        try:
            final_estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
            native = getattr(final_estimator, "feature_importances_", None)
            if native is not None and len(native) == len(feature_cols):
                native_df = pd.DataFrame({
                    "Feature": feature_cols,
                    "Importance": np.asarray(native, dtype=float),
                }).sort_values("Importance", ascending=False)
                native_df.to_csv(
                    os.path.join(output_dir, "feature_importance_xgboost_native.csv"),
                    index=False,
                )
                fig, ax = plt.subplots(figsize=(10, 7))
                native_plot = native_df.sort_values("Importance", ascending=True)
                ax.barh(native_plot["Feature"], native_plot["Importance"],
                        edgecolor="black", linewidth=0.4)
                ax.set_xlabel("Feature importance (model XGBoost)")
                ax.set_title("Kontribusi Fitur Bawaan XGBoost")
                ax.grid(axis="x", alpha=0.25)
                plt.tight_layout()
                fig.savefig(
                    os.path.join(output_dir, "feature_importance_xgboost_native.png"),
                    dpi=220, bbox_inches="tight",
                )
                plt.close(fig)
        except Exception as exc:
            print(f"[WARN] Native importance gagal untuk {model_name}: {exc}")

    if all_rows:
        combined = pd.DataFrame(all_rows)
        combined.to_csv(os.path.join(output_dir, "feature_importance_permutation_all_models.csv"),
                        index=False)
    print(f"[FEATURE IMPORTANCE] Hasil tersimpan di: {output_dir}")




def run_repeated_nested_cv(
    output_csv,
    output_dir,
    random_state=42,
    n_splits=5,
    n_repeats=5,
    inner_splits=3,
    xgb_n_iter=20,
    n_bootstrap=2000,
):
    """
    Repeated nested stratified CV untuk mengukur kestabilan generalisasi.
    Hyperparameter tuning dilakukan hanya di inner folds pada outer-training.
    Menghasilkan mean, SD, dan bootstrap IK95% dari prediksi out-of-fold.
    """
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.dummy import DummyClassifier

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(output_csv)

    feature_cols = [
        'Mean',
        'Standard_Deviation',
        'Maximum_Amplitude',
        'Kurtosis',
        'Skewness',
        'Zero_Crossing_Rate',
        'Dominant_Frequency',
        'Spectral_Entropy',
        'RMS_Bandwidth',
        'Spectral_Centroid',
        'Spectral_Energy',
        'Back_Azimuth',
        'Slowness',
        'Beam_Power'
    ]
    required = feature_cols + ["Label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom untuk repeated nested CV tidak tersedia: {missing}")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required).reset_index(drop=True)
    X = df[feature_cols].astype(float)
    le = LabelEncoder()
    y = le.fit_transform(df["Label"].astype(str))

    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < n_splits:
        raise ValueError(
            f"Repeated Stratified {n_splits}-Fold memerlukan minimal {n_splits} "
            f"sampel per kelas. Distribusi kelas: {dict(zip(le.classes_, counts))}"
        )

    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    metric_functions = {
        "Accuracy": accuracy_score,
        "Balanced_Accuracy": balanced_accuracy_score,
        "Precision_macro": lambda yt, yp: precision_recall_fscore_support(
            yt, yp, average="macro", zero_division=0
        )[0],
        "Recall_macro": lambda yt, yp: precision_recall_fscore_support(
            yt, yp, average="macro", zero_division=0
        )[1],
        "F1_macro": lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
    }

    # Store one out-of-fold prediction for every event in every repeat.
    predictions = {
        name: np.full((n_repeats, len(y)), -1, dtype=int)
        for name in ["SVM-RBF", "XGBoost", "Dummy"]
    }
    fold_rows = []
    svm_pipe, xgb_pipe, svm_grid, xgb_grid = build_pipelines(len(le.classes_))

    for fold_no, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=0):
        repeat_no = fold_no // n_splits
        fold_in_repeat = fold_no % n_splits + 1
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        min_train_class = int(np.bincount(y_tr).min())
        actual_inner_splits = min(inner_splits, min_train_class)
        if actual_inner_splits < 2:
            raise ValueError("Sampel kelas pada outer-training tidak cukup untuk inner CV.")
        inner_cv = StratifiedKFold(
            n_splits=actual_inner_splits,
            shuffle=True,
            random_state=random_state + fold_no + 1,
        )

        svm_search = GridSearchCV(
            clone(svm_pipe), svm_grid, scoring="f1_macro",
            cv=inner_cv, n_jobs=-1, refit=True, error_score="raise"
        )
        xgb_search = RandomizedSearchCV(
            clone(xgb_pipe), xgb_grid,
            n_iter=min(xgb_n_iter, int(np.prod([len(v) for v in xgb_grid.values()]))),
            scoring="f1_macro", cv=inner_cv, n_jobs=-1,
            random_state=random_state + fold_no + 1,
            refit=True, error_score="raise"
        )

        svm_search.fit(X_tr, y_tr)
        xgb_search.fit(X_tr, y_tr)
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_tr, y_tr)

        fold_models = {
            "SVM-RBF": svm_search,
            "XGBoost": xgb_search,
            "Dummy": dummy,
        }
        for model_name, fitted in fold_models.items():
            pred = fitted.predict(X_te)
            predictions[model_name][repeat_no, test_idx] = pred
            for metric_name, metric_fn in metric_functions.items():
                fold_rows.append({
                    "Repeat": repeat_no + 1,
                    "Fold": fold_in_repeat,
                    "Model": model_name,
                    "Metric": metric_name,
                    "Score": float(metric_fn(y_te, pred)),
                })

        print(
            f"Nested CV: repeat {repeat_no + 1}/{n_repeats}, "
            f"fold {fold_in_repeat}/{n_splits} selesai."
        )

    # Metrics per repeat: concatenate its 5 disjoint outer test folds,
    # so every event contributes exactly once in each repeat.
    repeat_rows = []
    for model_name, pred_matrix in predictions.items():
        for r in range(n_repeats):
            if np.any(pred_matrix[r] < 0):
                raise RuntimeError("Ada event yang tidak memperoleh prediksi out-of-fold.")
            for metric_name, metric_fn in metric_functions.items():
                repeat_rows.append({
                    "Repeat": r + 1,
                    "Model": model_name,
                    "Metric": metric_name,
                    "Score": float(metric_fn(y, pred_matrix[r])),
                })

    repeat_df = pd.DataFrame(repeat_rows)
    fold_df = pd.DataFrame(fold_rows)

    # Cluster bootstrap by event: an event's predictions across repeats
    # remain together when resampled.
    rng = np.random.RandomState(random_state)
    summary_rows = []
    for (model_name, metric_name), group in repeat_df.groupby(["Model", "Metric"]):
        vals = group["Score"].to_numpy(dtype=float)
        boot_means = []
        for _ in range(n_bootstrap):
            sampled_events = rng.choice(len(y), size=len(y), replace=True)
            sampled_scores = []
            for r in range(n_repeats):
                yp = predictions[model_name][r, sampled_events]
                yt = y[sampled_events]
                sampled_scores.append(metric_functions[metric_name](yt, yp))
            boot_means.append(float(np.mean(sampled_scores)))
        summary_rows.append({
            "Model": model_name,
            "Metric": metric_name,
            "Mean": float(np.mean(vals)),
            "SD": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "CI95_Lower": float(np.percentile(boot_means, 2.5)),
            "CI95_Upper": float(np.percentile(boot_means, 97.5)),
            "N_Repeats": int(len(vals)),
            "N_Events": int(len(y)),
        })

    summary_df = pd.DataFrame(summary_rows)
    fold_df.to_csv(os.path.join(output_dir, "nested_cv_fold_metrics.csv"), index=False)
    repeat_df.to_csv(os.path.join(output_dir, "nested_cv_repeat_metrics.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, "nested_cv_mean_sd_ci95.csv"), index=False)

    # Human-readable result table.
    display_df = summary_df.copy()
    display_df["Mean ± SD"] = display_df.apply(
        lambda row: f"{row['Mean']:.4f} ± {row['SD']:.4f}", axis=1
    )
    display_df["IK95%"] = display_df.apply(
        lambda row: f"{row['CI95_Lower']:.4f}–{row['CI95_Upper']:.4f}", axis=1
    )
    display_df[["Model", "Metric", "Mean ± SD", "IK95%", "N_Repeats", "N_Events"]].to_csv(
        os.path.join(output_dir, "nested_cv_results_display.csv"), index=False
    )
    print("\n=== HASIL REPEATED NESTED STRATIFIED CROSS-VALIDATION ===")
    print(display_df[["Model", "Metric", "Mean ± SD", "IK95%", "N_Repeats", "N_Events"]].to_string(index=False))
    print(f"\nHasil statistik tersimpan di: {output_dir}")
    return summary_df


def run_all_splits(output_csv, base_model_output, base_output_plots,
                   random_state=42, splits=None):
    """
    MODIFIED: Works with event-level data, removed obsolete aggregation.
    Menjalankan training + evaluasi untuk setiap skenario split secara berurutan.

    Untuk setiap test_size, pipeline akan:
    1. Melatih ulang SVM & XGBoost dengan split tersebut.
    2. Menyimpan model ke sub-folder  : {base_model_output}/split_{train}_{test}/
    3. Menyimpan semua plot & report ke: {base_output_plots}/split_{train}_{test}/

    Parameter
    ---------
    output_csv        : str         — Path CSV fitur (harus sudah ada).
    base_model_output : str         — Folder induk untuk semua model.
    base_output_plots : str         — Folder induk untuk semua plot.
    random_state      : int         — Seed reproducibility (default 42).
    splits            : list[float] — List test_size. Default: [0.4, 0.3, 0.2, 0.1].
    """
    if splits is None:
        # Nilai adalah proporsi TEST: 0.4=60:40, 0.3=70:30, dst.
        splits = SPLIT_SCENARIOS
    if any(not 0 < float(v) < 1 for v in splits):
        raise ValueError("Setiap test_size harus di antara 0 dan 1.")

    os.makedirs(base_model_output, exist_ok=True)
    os.makedirs(base_output_plots, exist_ok=True)
    summary_rows = []

    # Analisis deskriptif dataset/14 fitur dilakukan sekali sebelum training.
    feature_report_dir = os.path.join(base_output_plots, "feature_analysis")
    create_feature_dataset_report(output_csv, feature_report_dir)

    for test_size in splits:
        train_pct = int(round((1 - test_size) * 100))
        test_pct = int(round(test_size * 100))
        tag = f"split_{train_pct}_{test_pct}"

        model_dir = os.path.join(base_model_output, tag)
        plots_dir = os.path.join(base_output_plots, tag)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        print()
        print("╔" + "═" * 52 + "╗")
        print(f"║  SKENARIO: Split {train_pct}/{test_pct}  ".ljust(52) + "║")
        print("╚" + "═" * 52 + "╝")

        run_training(
            output_csv=output_csv,
            model_output=model_dir,
            test_size=test_size,
            random_state=random_state,
        )

        # ==============================================================
        # TEST PERFORMANCE CURVE
        # Menggunakan fixed hold-out testing set dari split tersebut.
        # Testing set tidak digunakan untuk fitting maupun hyperparameter tuning.
        # ==============================================================
        try:
            saved_curve = joblib.load(
                os.path.join(model_dir, "seismic_models.joblib")
            )

            X_train_curve = pd.read_csv(
                os.path.join(model_dir, "training_data.csv")
            )
            X_test_curve = saved_curve["X_test"]
            y_test_curve = saved_curve["y_test"]

            feature_cols_curve = saved_curve["feature_cols"]
            le_curve = saved_curve["label_encoder"]

            X_train_curve = X_train_curve[feature_cols_curve]
            y_train_curve = le_curve.transform(
                X_train_curve.assign(
                    Label=pd.read_csv(
                        os.path.join(model_dir, "training_data.csv")
                    )["Label"]
                )["Label"]
            )

            plot_test_performance_curve(
                model=saved_curve["svm_best"],
                X_train=X_train_curve,
                y_train=y_train_curve,
                X_test=X_test_curve,
                y_test=y_test_curve,
                model_name="SVM",
                output_dir=plots_dir,
                random_state=random_state,
            )

            plot_test_performance_curve(
                model=saved_curve["xgb_best"],
                X_train=X_train_curve,
                y_train=y_train_curve,
                X_test=X_test_curve,
                y_test=y_test_curve,
                model_name="XGBoost",
                output_dir=plots_dir,
                random_state=random_state,
            )

        except Exception as e:
            print(f"  [WARN] Test Performance Curve gagal: {e}")

        run_evaluation(
            output_csv=output_csv,
            model_output=model_dir,
            output_plots=plots_dir,
            test_size=test_size,
            random_state=random_state,
        )

        # Feature importance dihitung untuk setiap model/skenario split.
        save_model_feature_importance(
            model_dir=model_dir,
            output_dir=os.path.join(plots_dir, "feature_importance"),
            random_state=random_state,
        )

        # Kumpulkan ringkasan metrik (sudah event-level)
        saved = joblib.load(os.path.join(model_dir, "seismic_models.joblib"))
        X_test_saved = saved["X_test"]
        y_test_saved = saved["y_test"]

        for model_key, model_name in [("svm_best", "SVM"), ("xgb_best", "XGBoost")]:
            mdl = saved[model_key]
            y_pred = mdl.predict(X_test_saved)
            
            class_names_saved = saved["label_encoder"].classes_
            metrics = evaluate_statistics(
                y_test_saved, y_pred, class_names_saved, f"{model_name} — Split {train_pct}/{test_pct}"
            )
            cm = confusion_matrix(
                y_test_saved, y_pred,
                labels=np.arange(len(class_names_saved))
            )

            # Simpan precision, recall, F1 dan support untuk setiap kelas.
            per_class = classification_report(
                y_test_saved, y_pred,
                labels=np.arange(len(class_names_saved)),
                target_names=[str(c) for c in class_names_saved],
                output_dict=True, zero_division=0,
            )
            per_class_rows = []
            for class_name in class_names_saved:
                row = per_class[str(class_name)]
                per_class_rows.append({
                    "Split": f"{train_pct}/{test_pct}",
                    "Model": model_name,
                    "Class": str(class_name),
                    "Precision": row["precision"],
                    "Recall": row["recall"],
                    "F1_score": row["f1-score"],
                    "Support": int(row["support"]),
                })
            pd.DataFrame(per_class_rows).to_csv(
                os.path.join(model_dir, f"per_class_metrics_{model_name.lower().replace(' ', '_')}.csv"),
                index=False,
            )

            summary_row = {
                "Split": f"{train_pct}/{test_pct}",
                "Model": model_name,
                "N_Total": saved.get("n_total", len(y_test_saved)),
                "N_Train": saved.get("n_train", np.nan),
                "N_Test": saved.get("n_test", len(y_test_saved)),
                **{k: round(float(v), 4) if pd.notna(v) else np.nan for k, v in metrics.items()},
                "Confusion_Matrix": json.dumps(cm.tolist()),
            }
            summary_rows.append(summary_row)

        print(f"\n✅ Selesai: Split {train_pct}/{test_pct}")
        print(f"   Model  → {model_dir}")
        print(f"   Plots  → {plots_dir}")

    print()
    print("╔" + "═" * 52 + "╗")
    print("║  RINGKASAN SEMUA SKENARIO SPLIT                    ║")
    print("╚" + "═" * 52 + "╝")
    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))

    # Gabungkan semua laporan per kelas dari tiap split dan model.
    per_class_files = []
    for root, _, files in os.walk(base_model_output):
        for filename in files:
            if filename.startswith("per_class_metrics_") and filename.endswith(".csv"):
                per_class_files.append(os.path.join(root, filename))
    if per_class_files:
        per_class_frames = [pd.read_csv(fp) for fp in per_class_files]
        pd.concat(per_class_frames, ignore_index=True).to_csv(
            os.path.join(base_output_plots, "summary_per_class_metrics.csv"), index=False
        )

    summary_path = os.path.join(base_output_plots, "summary_all_splits.csv")
    df_summary.to_csv(summary_path, index=False)
    # Simpan juga tabel ringkas berformat desimal dan semua metrik per split.
    metrics_path = os.path.join(base_output_plots, "summary_all_splits_metrics.csv")
    df_summary.to_csv(metrics_path, index=False)
    print(f"\nRingkasan disimpan: {summary_path}")
    print(f"Ringkasan metrik lengkap: {metrics_path}")

    # Evaluasi kestabilan yang terpisah: repeated nested stratified CV.
    repeated_dir = os.path.join(base_output_plots, "repeated_nested_cv")
    run_repeated_nested_cv(
        output_csv=output_csv,
        output_dir=repeated_dir,
        random_state=random_state,
        n_splits=5,
        n_repeats=5,
        inner_splits=3,
        xgb_n_iter=20,
        n_bootstrap=2000,
    )

    return df_summary


# ===========================================================================
# ARGUMENT PARSER
# ===========================================================================

def load_station_coords(station_coords_arg):
    """
    Memuat koordinat stasiun dari argumen --station_coords.

    Mendukung dua format:
      1. JSON string : '{"R0279": [-7.5401, 110.4460], "R265F": [-7.5412, 110.4475]}'
      2. Path file   : ./my_station_coords.json

    Jika argumen None, mengembalikan koordinat default (Merapi Array).

    Parameter
    ---------
    station_coords_arg : str | None

    Return
    ------
    dict  — {kode_stasiun: (lat, lon)}
    """
    if station_coords_arg is None:
        print("  Menggunakan koordinat default (Merapi Array).")
        return DEFAULT_STATION_COORDS

    if os.path.isfile(station_coords_arg):
        with open(station_coords_arg, "r") as f:
            raw = json.load(f)
    else:
        raw = json.loads(station_coords_arg)

    coords = {k: tuple(v) for k, v in raw.items()}
    print(f"  Koordinat dimuat: {list(coords.keys())}")
    return coords


# ===========================================================================
# TAHAP 4 — PREDICTION
# ===========================================================================

def plot_prediction_overview(results_df, class_names, output_dir, tag):
    """
    Plot ringkasan distribusi prediksi:
    - Bar chart distribusi kelas (SVM & XGBoost side-by-side)
    - Pie chart proporsi kelas (XGBoost)
    - Agreement matrix SVM vs XGBoost

    Output: prediction_overview_{tag}.png
    """
    n_classes  = len(class_names)
    SVM_COLOR  = "#4472C4"
    XGB_COLOR  = "#ED7D31"

    svm_counts = results_df["SVM_Pred_Label"].value_counts().reindex(class_names, fill_value=0)
    xgb_counts = results_df["XGB_Pred_Label"].value_counts().reindex(class_names, fill_value=0)
    x     = np.arange(n_classes)
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Ringkasan Prediksi — {tag}", fontsize=13, fontweight="bold")

    # ── Subplot 1: Bar distribusi ──
    ax = axes[0]
    b1 = ax.bar(x - width/2, svm_counts.values, width, label="SVM",
                color=SVM_COLOR, zorder=3)
    b2 = ax.bar(x + width/2, xgb_counts.values, width, label="XGBoost",
                color=XGB_COLOR, zorder=3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(str(int(h)),
                    xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah Sampel Terprediksi")
    ax.set_title("Distribusi Kelas Prediksi", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Subplot 2: Pie chart (XGBoost) ──
    ax = axes[1]
    colors_pie  = plt.cm.Set2(np.linspace(0, 0.85, n_classes))
    nonzero_idx = xgb_counts.values > 0
    ax.pie(
        xgb_counts.values[nonzero_idx],
        labels=np.array(class_names)[nonzero_idx],
        autopct="%1.1f%%",
        colors=colors_pie[nonzero_idx],
        startangle=90,
        textprops={"fontsize": 9},
    )
    ax.set_title("Proporsi Prediksi (XGBoost)", fontsize=11, fontweight="bold")

    # ── Subplot 3: Agreement matrix SVM vs XGBoost ──
    ax = axes[2]
    cls_to_idx = {cn: i for i, cn in enumerate(class_names)}
    agree_mat  = np.zeros((n_classes, n_classes), dtype=int)
    for _, row in results_df.iterrows():
        i = cls_to_idx.get(row["SVM_Pred_Label"], -1)
        j = cls_to_idx.get(row["XGB_Pred_Label"], -1)
        if i >= 0 and j >= 0:
            agree_mat[i, j] += 1
    im = ax.imshow(agree_mat, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("XGBoost Prediksi", fontsize=9)
    ax.set_ylabel("SVM Prediksi", fontsize=9)
    ax.set_title("Agreement Matrix (SVM vs XGBoost)", fontsize=11, fontweight="bold")
    mx = agree_mat.max() if agree_mat.max() > 0 else 1
    for i in range(n_classes):
        for j in range(n_classes):
            v = agree_mat[i, j]
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=9, color="white" if v > mx * 0.6 else "black")

    plt.tight_layout()
    path = os.path.join(output_dir, f"prediction_overview_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")


def plot_prediction_confidence(results_df, class_names, output_dir, tag):
    """
    Plot distribusi confidence (max probability) prediksi:
    - Violin confidence per kelas (SVM & XGBoost)
    - Histogram confidence gabungan

    Output: prediction_confidence_{tag}.png
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Distribusi Confidence Prediksi — {tag}", fontsize=13, fontweight="bold")

    for ax, (model_name, conf_col, pred_col, color) in zip(
        axes[:2],
        [
            ("SVM",     "SVM_Confidence", "SVM_Pred_Label", "#4472C4"),
            ("XGBoost", "XGB_Confidence", "XGB_Pred_Label", "#ED7D31"),
        ],
    ):
        data_per_class = []
        labels_present = []
        for cn in class_names:
            subset = results_df[results_df[pred_col] == cn][conf_col]
            if len(subset) > 0:
                data_per_class.append(subset.values)
                labels_present.append(cn)
        if data_per_class:
            vp = ax.violinplot(
                data_per_class,
                positions=range(len(data_per_class)),
                showmeans=True, showmedians=True,
            )
            for pc in vp["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.6)
            vp["cmeans"].set_color("red")
            vp["cmedians"].set_color("blue")
        ax.set_xticks(range(len(labels_present)))
        ax.set_xticklabels(labels_present, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Confidence (Max Prob.)")
        ax.set_title(f"{model_name} — Confidence per Kelas", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    # ── Subplot 3: Histogram gabungan ──
    ax = axes[2]
    ax.hist(results_df["SVM_Confidence"], bins=20, alpha=0.6,
            color="#4472C4", label="SVM", edgecolor="white", linewidth=0.5)
    ax.hist(results_df["XGB_Confidence"], bins=20, alpha=0.6,
            color="#ED7D31", label="XGBoost", edgecolor="white", linewidth=0.5)
    ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.7, label="Threshold 0.5")
    ax.axvline(x=0.8, color="green", linestyle="--", alpha=0.7, label="High conf. 0.8")
    ax.set_xlabel("Confidence (Max Probability)")
    ax.set_ylabel("Frekuensi")
    ax.set_title("Histogram Confidence Keseluruhan", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, f"prediction_confidence_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")


def plot_prediction_per_sample(results_df, class_names, model_name,
                                output_dir, tag, max_samples=40):
    """
    Stacked horizontal bar chart probabilitas prediksi per sampel.

    Perbaikan:
    - Deteksi prefix kolom probabilitas secara dinamis
      (mendukung 'SVM_Prob_', 'XGB_Prob_', 'XGBoost_Prob_', dll.)
    - Fallback ke confidence bar jika kolom prob tidak tersedia
    """
    # ── Deteksi prefix kolom probabilitas ────────────────────────────
    def _find_prob_col(df, model_name, class_name):
        candidates = [
            f"{model_name}_Prob_{class_name}",
            f"{model_name.lower()}_Prob_{class_name}",
            f"{model_name.lower()}_prob_{class_name}",
        ]
        # Tambahan: coba tebak prefix dari kolom yang ada
        for col in df.columns:
            col_low = col.lower()
            if "prob" in col_low and class_name.lower() in col_low:
                mn_variants = [
                    model_name.lower(),
                    model_name[:3].lower(),   # misal 'xgb' dari 'XGBoost'
                    model_name.replace("Boost","").lower(),
                ]
                for mv in mn_variants:
                    if col_low.startswith(mv):
                        candidates.append(col)
                        break
        for c in candidates:
            if c in df.columns:
                return c
        return None

    pred_col = f"{model_name}_Pred_Label"
    conf_col = f"{model_name}_Confidence"

    if pred_col not in results_df.columns:
        print(f"   [WARN] Kolom {pred_col} tidak ditemukan, skip per-sample plot.")
        return

    df_plot = results_df.copy()
    if len(df_plot) > max_samples:
        df_plot = df_plot.sample(max_samples, random_state=42).reset_index(drop=True)

    # Cek apakah kolom probabilitas tersedia
    prob_col_map = {
        cn: _find_prob_col(df_plot, model_name, cn)
        for cn in class_names
    }
    has_prob = any(v is not None for v in prob_col_map.values())

    colors = plt.cm.Set2(np.linspace(0, 0.85, len(class_names)))
    n      = len(df_plot)

    fig, ax = plt.subplots(figsize=(13, max(6, n * 0.38)))

    if has_prob:
        # ── Mode 1: Stacked bar probabilitas ─────────────────────────
        left = np.zeros(n)
        for i, cn in enumerate(class_names):
            col = prob_col_map.get(cn)
            if col is None:
                continue
            vals = df_plot[col].fillna(0).values
            bars = ax.barh(range(n), vals, left=left,
                           color=colors[i], label=cn,
                           edgecolor="white", linewidth=0.3)
            # Anotasi nilai jika cukup lebar
            for bar, v in zip(bars, vals):
                if v > 0.12:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:.2f}",
                        ha="center", va="center",
                        fontsize=6.5, color="white", fontweight="bold",
                    )
            left += vals

        ax.set_xlabel("Probabilitas", fontsize=10)
        ax.set_xlim(0, 1.5)

    else:
        # ── Mode 2: Fallback — confidence bar ─────────────────────────
        # Warna bar sesuai kelas prediksi
        CLASS_COLORS = {
            "Regional_Earthquake"  : "#2196F3",
            "Multiphase": "#E91E63",
            "Rockfall"  : "#FF9800",
            "VTB"       : "#4CAF50",
        }
        bar_colors = [
            CLASS_COLORS.get(df_plot[pred_col].iloc[i], "#607D8B")
            for i in range(n)
        ]
        conf_vals = df_plot[conf_col].fillna(0).values if conf_col in df_plot.columns \
                    else np.zeros(n)

        ax.barh(range(n), conf_vals, color=bar_colors,
                edgecolor="white", linewidth=0.3)
        ax.axvline(0.8, color="green",  linestyle="--",
                   linewidth=1, alpha=0.7, label="High conf 0.8")
        ax.axvline(0.5, color="orange", linestyle="--",
                   linewidth=1, alpha=0.7, label="Low conf 0.5")
        ax.set_xlabel("Confidence (Max Probability)", fontsize=10)
        ax.set_xlim(0, 1.15)

        # Legend patch per kelas
        patches = [
            mpatches.Patch(color=v, label=k)
            for k, v in CLASS_COLORS.items()
            if k in df_plot[pred_col].values
        ]
        ax.legend(handles=patches, loc="lower right",
                  fontsize=9, title="Kelas Prediksi")

        fig.text(0.5, 0.01,
                 "⚠ Kolom probabilitas tidak tersedia — menampilkan confidence",
                 ha="center", fontsize=8.5, color="gray", style="italic")

    # ── Anotasi label prediksi + confidence di sebelah kanan bar ─────
    if pred_col in df_plot.columns:
        for idx in range(n):
            lbl  = df_plot[pred_col].iloc[idx]
            conf = df_plot[conf_col].iloc[idx] \
                   if conf_col in df_plot.columns else 0.0
            ax.text(
                1.02, idx,
                f"{lbl} ({conf:.2f})",
                va="center", fontsize=7.5, color="black",
            )

    # Sumbu Y: event label
    event_labels = (
        df_plot["Event"].tolist()
        if "Event" in df_plot.columns
        else [str(i) for i in range(n)]
    )
    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [str(e)[:35] for e in event_labels], fontsize=7,
    )

    mode_str = "Probabilitas" if has_prob else "Confidence (Fallback)"
    ax.set_title(
        f"{model_name} — {mode_str} per Sampel [{tag}]",
        fontsize=11, fontweight="bold",
    )
    if has_prob:
        ax.legend(loc="lower right", fontsize=9,
                  bbox_to_anchor=(1.45, 0))
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(
        output_dir, f"prediction_per_sample_{model_name}_{tag}.png"
    )
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")

def plot_prediction_accuracy_vs_true(results_df, class_names, output_dir, tag):
    """
    Confusion matrix prediksi vs label aktual.
    Hanya dipanggil jika kolom 'True_Label' tersedia.

    Output: prediction_accuracy_{tag}.png
    """
    if "True_Label" not in results_df.columns:
        return

    y_true = results_df["True_Label_Enc"].values
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Evaluasi Prediksi vs Label Aktual — {tag}",
                 fontsize=13, fontweight="bold")

    for ax, (name, pred_col) in zip(axes, [
        ("SVM",     "SVM_Pred_Enc"),
        ("XGBoost", "XGB_Pred_Enc"),
    ]):
        y_pred = results_df[pred_col].values
        cm     = confusion_matrix(y_true, y_pred)
        disp   = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(cmap="Blues", xticks_rotation=30, ax=ax, colorbar=False)
        acc = accuracy_score(y_true, y_pred)
        ax.set_title(f"{name} — Accuracy: {acc:.3f}", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, f"prediction_accuracy_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")

def plot_prediction_waveform_examples(
    results_df, data_dir, class_names, output_dir, tag,
    n_samples=5, random_state=42,
    paz=None, prefilter=None, target_fs=None, fmin=None, fmax=None,
):
    """
    Plot contoh waveform dari folder input prediksi.

    Perbaikan utama:
    - Ambil segmen 120 detik dari TENGAH sinyal (bukan dari awal),
      karena file harian sering noise di awal/akhir
    - Preprocessing ringan untuk waveform display tanpa bandpass filter ulang
      karena input diasumsikan sudah difilter 1–20 Hz
    - Instrument correction HANYA untuk fitur numerik, bukan display
    - Lookup event_id diperbaiki: coba match exact dulu, fallback partial
    - Tampilan spektrum tidak mengubah waveform dengan bandpass filter tambahan
    """
    if paz       is None: paz       = _DEFAULT_PAZ
    if prefilter is None: prefilter = _PREFILTER
    if target_fs is None: target_fs = _TARGET_FS
    if fmin      is None: fmin      = _FMIN
    if fmax      is None: fmax      = _FMAX

    CLASS_COLORS = {
        "Regional_Earthquake"  : "#2196F3",
        "Multiphase": "#E91E63",
        "Rockfall"  : "#FF9800",
        "VTB"       : "#4CAF50",
    }
    DEFAULT_COLOR = "#607D8B"
    DISPLAY_DURATION = 120   # detik yang ditampilkan

    # ── Helper: deteksi file SEED ─────────────────────────────────────
    def _is_seed_file(fname):
        if fname.lower().endswith(".mseed"):
            return True
        parts = fname.split(".")
        if len(parts) >= 5:
            if parts[-1].isdigit() and len(parts[-1]) <= 3:
                if parts[-2].isdigit() and len(parts[-2]) == 4:
                    return True
        return False

    # ── Helper: event_id dari nama file ──────────────────────────────
    def _event_id_from_fname(fname):
        clean = fname.replace(".mseed", "")
        p_us  = clean.split("_")
        p_dot = clean.split(".")
        if len(p_us) >= 3 and len(p_us[0]) == 8:
            return "_".join(p_us[:3])
        elif len(p_dot) >= 7:
            return f"{p_dot[-2]}.{p_dot[-1]}"
        elif len(p_dot) >= 2:
            return f"{p_dot[-2]}.{p_dot[-1]}"
        return clean

    # ── Helper: lookup prediksi dari results_df ───────────────────────
    def _lookup_pred(results_df, event_id):
        col = results_df["Event"].astype(str)
        print(f"   [DEBUG] Mencari event_id: '{event_id}'")
        print(f"   [DEBUG] Sample Events di results_df: {col.values[:3]}")

        # Exact match
        exact = results_df[col == event_id]
        if len(exact) > 0:
            print(f"   [DEBUG] Exact match ditemukan")
            return exact.iloc[0]

        # Partial match
        partial = results_df[col.str.contains(
            event_id.replace(".", r"\."), regex=True, na=False
        )]
        if len(partial) > 0:
            print(f"   [DEBUG] Partial match: {partial['Event'].values[:2]}")
            return partial.iloc[0]

        print(f"   [DEBUG] TIDAK DITEMUKAN — event_id={event_id}")
        return None
    
    # ── Helper: preprocessing ringan untuk DISPLAY (tanpa instr. corr) ─
    def _preprocess_for_display(st_raw, paz, prefilter, target_fs, fmin, fmax):
        """
        Preprocessing untuk tampilan waveform (data per-event, sudah dipotong).
        Urutan: taper → instrument correction. Bandpass tidak diulang karena
        input diasumsikan sudah difilter 1–20 Hz.
        """
        st_out = Stream()
        for tr in st_raw:
            try:
                t = tr.copy()

                # 1. Detrend
                # t.detrend("demean")
                # t.detrend("linear")

                # 2. Isi gap/NaN
                # data = t.data.astype(np.float64)
                # if np.ma.is_masked(data):
                #     data = data.filled(np.nan)
                # nan_mask = np.isnan(data)
                # if nan_mask.any():
                #     idx   = np.arange(len(data))
                #     valid = idx[~nan_mask]
                #     if len(valid) >= 2:
                #         data = np.interp(idx, valid, data[valid])
                #     elif len(valid) == 1:
                #         data[:] = data[valid[0]]
                #     else:
                #         continue
                # t.data = data.astype(np.float64)  # simulate butuh float64

                # 3. Taper (2% untuk data per-event yang pendek)
                t.taper(max_percentage=0.02, type="cosine")

                # 4. Instrument correction
                min_samples_needed = int(1.0 / prefilter[0] * t.stats.sampling_rate * 3)
                if len(t.data) >= min_samples_needed:
                    t.stats.paz = paz
                    t.simulate(
                        paz_remove=paz,
                        remove_sensitivity=True,
                        pre_filt=prefilter,
                    )
                else:
                    print(f"   [WARN] {t.stats.station}: data terlalu pendek "
                        f"untuk instrument correction, skip")

                # 5. Resample ke target_fs
                # if t.stats.sampling_rate != target_fs:
                #     t.resample(target_fs)

                # 6. Bandpass filter
                # nyq       = t.stats.sampling_rate / 2.0
                # safe_fmax = min(fmax, nyq * 0.9)
                # t.filter(
                #     "bandpass",
                #     freqmin=fmin,
                #     freqmax=safe_fmax,
                #     corners=4,
                #     zerophase=True,
                # )

                st_out += t

            except Exception as e:
                print(f"   [WARN] Display preprocess gagal "
                    f"{tr.stats.station}.{tr.stats.channel}: {e}")
                # Jangan fallback ke raw — skip saja agar tidak misleading
                continue

        return st_out

    # ── Kumpulkan file ────────────────────────────────────────────────
    all_files = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if _is_seed_file(f):
                all_files.append(os.path.join(root, f))

    if not all_files:
        print(f"   [WARN] Tidak ada file SEED di: {data_dir}")
        return

        # ── Buat dict: event_id → filepath ───────────────────────────────
    eid2path = {}
    for fp in all_files:
        eid = _event_id_from_fname(os.path.basename(fp))
        eid2path[eid] = fp

    def _resolve_path(eid):
        if eid in eid2path:
            return eid2path[eid]
        for k, v in eid2path.items():
            if eid in k or k in eid:
                return v
        return None

    # ── Pilih sampel kuratif: agreed per kelas + conflict ─────────────
    df_r     = results_df.copy()
    df_r["_eid"] = df_r["Event"].astype(str)
    CLASS_COLORS_CONFLICT = "#9C27B0"  # ungu untuk conflict

    selected_meta = []   # list of dict
    used_eids     = set()

    # 1) Satu agreed sample per kelas (confidence XGB tertinggi)
    for cls in class_names:
        agreed = df_r[
            (df_r["SVM_Pred_Label"] == cls) &
            (df_r["XGB_Pred_Label"] == cls)
        ].sort_values("XGB_Confidence", ascending=False)

        if len(agreed) == 0:
            print(f"   [WARN] Tidak ada agreed sample untuk kelas '{cls}'")
            continue

        for _, row in agreed.iterrows():
            eid = row["_eid"]
            fp  = _resolve_path(eid)
            if fp is None or eid in used_eids:
                continue
            used_eids.add(eid)
            selected_meta.append({
                "filepath":    fp,
                "category":    f"Agreed — {cls}",
                "wave_color":  CLASS_COLORS.get(cls, DEFAULT_COLOR),
                "svm_label":   row.get("SVM_Pred_Label", "N/A"),
                "svm_conf":    row.get("SVM_Confidence", 0.0),
                "xgb_label":   row.get("XGB_Pred_Label", "N/A"),
                "xgb_conf":    row.get("XGB_Confidence", 0.0),
            })
            break

    # 2) Satu conflict sample (rata-rata confidence tertinggi)
    conflict = df_r[df_r["SVM_Pred_Label"] != df_r["XGB_Pred_Label"]].copy()
    if len(conflict) > 0:
        conflict["_avg_conf"] = (
            conflict["SVM_Confidence"] + conflict["XGB_Confidence"]
        ) / 2
        conflict = conflict.sort_values("_avg_conf", ascending=False)
        for _, row in conflict.iterrows():
            eid = row["_eid"]
            fp  = _resolve_path(eid)
            if fp is None or eid in used_eids:
                continue
            used_eids.add(eid)
            selected_meta.append({
                "filepath":    fp,
                "category":    "Conflict — SVM≠XGBoost",
                "wave_color":  CLASS_COLORS_CONFLICT,
                "svm_label":   row.get("SVM_Pred_Label", "N/A"),
                "svm_conf":    row.get("SVM_Confidence", 0.0),
                "xgb_label":   row.get("XGB_Pred_Label", "N/A"),
                "xgb_conf":    row.get("XGB_Confidence", 0.0),
            })
            break
    else:
        print("   [INFO] Tidak ada conflict sample.")

    n_pick = len(selected_meta)
    print(f"   Waveform plot: {n_pick} sampel kuratif "
          f"({n_pick - (1 if conflict is not None and len(conflict) > 0 else 0)} agreed "
          f"+ {'1' if any(m['category'].startswith('Conflict') for m in selected_meta) else '0'} conflict)")

    # ── Setup figure ──────────────────────────────────────────────────
    fig, axes = plt.subplots(n_pick, 2, figsize=(16, 4.5 * n_pick))
    if n_pick == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    fig.suptitle(
        f"Contoh Waveform Prediksi — {tag}\n"
        f"(1 per kelas sepakat  +  1 konflik  |  "
        f"{' | '.join(class_names)})",
        fontsize=13, fontweight="bold", y=1.01,
    )

    for row_idx, meta in enumerate(selected_meta):
        filepath  = meta["filepath"]
        fname     = os.path.basename(filepath)
        event_id  = _event_id_from_fname(fname)
        ax_wave   = axes[row_idx, 0]
        ax_spec   = axes[row_idx, 1]

        svm_label  = meta["svm_label"]
        svm_conf   = meta["svm_conf"]
        xgb_label  = meta["xgb_label"]
        xgb_conf   = meta["xgb_conf"]
        wave_color = meta["wave_color"]
        category   = meta["category"]

        # ── Baca file ─────────────────────────────────────────────────
        st = Stream()
        try:
            try:
                st += read(filepath, format="MSEED")
            except Exception:
                st += read(filepath)
        except Exception as e:
            print(f"   [WARN] Gagal baca {fname}: {e}")
            for ax in [ax_wave, ax_spec]:
                ax.text(0.5, 0.5, f"Gagal baca file\n{fname}",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="red")
                ax.set_xticks([]); ax.set_yticks([])
            continue

        if len(st) == 0:
            for ax in [ax_wave, ax_spec]:
                ax.text(0.5, 0.5, f"Stream kosong\n{fname}",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="red")
                ax.set_xticks([]); ax.set_yticks([])
            continue

        st.merge(fill_value=0)

        # ── Preprocessing ringan untuk display ───────────────────────
        try:
            st_proc = _preprocess_for_display(st, paz, prefilter, target_fs, fmin, fmax)
        except Exception as e:
            print(f"   [WARN] Preprocess display gagal {fname}: {e}")
            st_proc = st

        tr = st_proc[0]
        fs = tr.stats.sampling_rate

        # ── Ambil 120 detik dari TENGAH sinyal ───────────────────────
        total_samples   = len(tr.data)
        display_samples = int(DISPLAY_DURATION * fs)

        if total_samples > display_samples:
            # Ambil dari tengah
            mid   = total_samples // 2
            start = max(0, mid - display_samples // 2)
            end   = start + display_samples
            data_disp = tr.data[start:end].astype(float)
        else:
            data_disp = tr.data.astype(float)

        times = np.arange(len(data_disp)) / fs

        # ── Plot waveform ─────────────────────────────────────────────
        ax_wave.plot(times, data_disp, color=wave_color,
                     linewidth=0.7, alpha=0.9)
        ax_wave.set_xlabel("Waktu (s)", fontsize=9)
        ax_wave.set_ylabel("Amplitudo (m/s)", fontsize=9)
        ax_wave.grid(True, alpha=0.25)
        ax_wave.spines["top"].set_visible(False)
        ax_wave.spines["right"].set_visible(False)
        ax_wave.set_title(
            f"[{category}]  Event: {event_id}  |  "
            f"Sta: {tr.stats.station}  Ch: {tr.stats.channel}  "
            f"[{DISPLAY_DURATION}s dari tengah]",
            fontsize=9, fontweight="bold", pad=4,
        )

        # Anotasi prediksi
        ax_wave.text(
            0.01, 0.97,
            f"SVM     → {svm_label}  (conf: {svm_conf:.3f})\n"
            f"XGBoost → {xgb_label}  (conf: {xgb_conf:.3f})",
            transform=ax_wave.transAxes,
            fontsize=9, verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.92),
        )

        # Badge agree/conflict
        if svm_label == xgb_label and svm_label != "N/A":
            agree_txt, agree_color = "✓ Agree", "#2e7d32"
        elif svm_label == "N/A":
            agree_txt, agree_color = "? No data", "#888888"
        else:
            agree_txt, agree_color = "✗ Conflict", "#c62828"

        ax_wave.text(
            0.99, 0.97, agree_txt,
            transform=ax_wave.transAxes, fontsize=8.5,
            verticalalignment="top", horizontalalignment="right",
            color=agree_color, fontweight="bold",
        )

        # Info durasi total
        total_dur = total_samples / fs
        ax_wave.text(
            0.99, 0.03,
            f"Total: {total_dur:.0f}s | SR: {fs:.0f} Hz",
            transform=ax_wave.transAxes, fontsize=7.5,
            verticalalignment="bottom", horizontalalignment="right",
            color="gray",
        )

        # ── Plot spektrum dari segmen yang ditampilkan ────────────────
        N       = len(data_disp)
        freqs   = np.fft.rfftfreq(N, d=1.0 / fs)
        fft_amp = np.abs(np.fft.rfft(data_disp))

        # Batasi ke 0.5 Hz hingga Nyquist yang wajar
        nyq_display = min(fmax * 2.5, fs / 2 * 0.95)
        mask_f = (freqs >= 0.5) & (freqs <= nyq_display)

        if mask_f.any() and np.any(fft_amp[mask_f] > 0):
            ax_spec.semilogy(freqs[mask_f], fft_amp[mask_f],
                             color=wave_color, linewidth=0.8, alpha=0.9)

        # Arsir region bandpass
        ax_spec.axvspan(fmin, fmax, alpha=0.1, color=wave_color,
                        label=f"Bandpass {fmin}–{fmax} Hz")
        ax_spec.axvline(fmin, color=wave_color, linestyle="--",
                        linewidth=0.9, alpha=0.7)
        ax_spec.axvline(fmax, color=wave_color, linestyle="--",
                        linewidth=0.9, alpha=0.7)

        ax_spec.set_xlabel("Frekuensi (Hz)", fontsize=9)
        ax_spec.set_ylabel("Amplitudo Spektral", fontsize=9)
        ax_spec.set_title(
            f"Spektrum — {tr.stats.station} [{DISPLAY_DURATION}s]",
            fontsize=9, fontweight="bold",
        )
        ax_spec.legend(fontsize=8, loc="upper right")
        ax_spec.grid(True, alpha=0.25, which="both")
        ax_spec.spines["top"].set_visible(False)
        ax_spec.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, f"waveform_examples_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")

# ===========================================================================
# SAVE ALL WAVEFORMS — Simpan satu PNG per event ke subfolder per kelas
# ===========================================================================

def save_all_waveforms(
        results_df, data_dir, class_names, output_dir, tag,
        paz=None, prefilter=None, target_fs=None, fmin=None, fmax=None,
        use_xgb_for_folder=True,
    ):
    """
    Menyimpan SEMUA waveform hasil prediksi, satu file PNG per event.

    Struktur output:
        output_dir/
            waveforms_{tag}/
                Agreed/
                    Regional_Earthquake/    → {event_id}_{station}.png
                    Multiphase/
                    Rockfall/
                    VTB/
                Conflict/        → SVM ≠ XGBoost
                    {event_id}_{station}.png

    Format plot per file:
        [kiri] Waveform 120s dari tengah  |  [kanan] Spektrum log-y

    Parameter
    ---------
    results_df       : pd.DataFrame  — Output dari run_prediction().
    data_dir         : str           — Folder MiniSEED input.
    class_names      : list[str]     — Nama kelas dari LabelEncoder.
    output_dir       : str           — Folder root penyimpanan.
    tag              : str           — Tag split (misal "split_90_10").
    use_xgb_for_folder : bool        — Gunakan label XGBoost untuk nama
                                       subfolder (default True).
    """
    if paz       is None: paz       = _DEFAULT_PAZ
    if prefilter is None: prefilter = _PREFILTER
    if target_fs is None: target_fs = _TARGET_FS
    if fmin      is None: fmin      = _FMIN
    if fmax      is None: fmax      = _FMAX

    CLASS_COLORS = {
        "Regional_Earthquake"  : "#2196F3",
        "Multiphase": "#E91E63",
        "Rockfall"  : "#FF9800",
        "VTB"       : "#4CAF50",
    }
    CONFLICT_COLOR   = "#9C27B0"
    DEFAULT_COLOR    = "#607D8B"
    DISPLAY_DURATION = 120

    # ── Buat subfolder ────────────────────────────────────────────────
    root_out = os.path.join(output_dir, f"waveforms_{tag}")
    for cls in class_names:
        os.makedirs(os.path.join(root_out, "Agreed", cls), exist_ok=True)
    os.makedirs(os.path.join(root_out, "Conflict"), exist_ok=True)

    # ── Helper: deteksi file SEED ─────────────────────────────────────
    def _is_seed_file(fname):
        if fname.lower().endswith(".mseed"):
            return True
        parts = fname.split(".")
        if len(parts) >= 5:
            if parts[-1].isdigit() and len(parts[-1]) <= 3:
                if parts[-2].isdigit() and len(parts[-2]) == 4:
                    return True
        return False

    # ── Helper: event_id dari nama file ──────────────────────────────
    def _event_id_from_fname(fname):
        clean = fname.replace(".mseed", "")
        p_us  = clean.split("_")
        p_dot = clean.split(".")
        if len(p_us) >= 3 and len(p_us[0]) == 8:
            return "_".join(p_us[:3])
        elif len(p_dot) >= 2:
            return f"{p_dot[-2]}.{p_dot[-1]}"
        return clean

    # ── Helper: resolve event_id → baris results_df ──────────────────
    def _lookup(eid):
        col   = results_df["Event"].astype(str)
        exact = results_df[col == eid]
        if len(exact) > 0:
            return exact.iloc[0]
        partial = results_df[col.str.contains(
            eid.replace(".", r"\."), regex=True, na=False
        )]
        return partial.iloc[0] if len(partial) > 0 else None

    # ── Helper: preprocessing untuk display ──────────────────────────
    def _preprocess(st_raw):
        st_out = Stream()
        for tr in st_raw:
            try:
                t = tr.copy()
                # t.detrend("demean")
                t.taper(max_percentage=0.02, type="cosine")

                min_needed = int(1.0 / prefilter[0] * t.stats.sampling_rate * 3)
                if len(t.data) >= min_needed:
                    t.stats.paz = paz
                    t.simulate(paz_remove=paz,
                               remove_sensitivity=True,
                               pre_filt=prefilter)
                else:
                    print(f"   [WARN] {t.stats.station}: terlalu pendek, "
                          f"skip instrument correction")
                
                # if t.stats.sampling_rate != target_fs:
                #     t.resample(target_fs)

                # nyq       = t.stats.sampling_rate / 2.0
                # safe_fmax = min(fmax, nyq * 0.9)
                # t.filter("bandpass", freqmin=fmin, freqmax=safe_fmax,
                #          corners=4, zerophase=True)
                st_out += t
            except Exception as e:
                print(f"   [WARN] preprocess {tr.stats.station}: {e}")
        return st_out

    # ── Kumpulkan semua file SEED ─────────────────────────────────────
    all_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(data_dir)
        for f in files if _is_seed_file(f)
    ]
    if not all_files:
        print(f"   [WARN] Tidak ada file SEED di: {data_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  SAVE ALL WAVEFORMS — {len(all_files)} file ditemukan")
    print(f"  Output: {root_out}")
    print(f"{'='*60}")

    saved_ok  = 0
    saved_err = 0
    counter   = {"Agreed": {cls: 0 for cls in class_names}, "Conflict": 0}

    for i, filepath in enumerate(all_files, 1):
        fname    = os.path.basename(filepath)
        event_id = _event_id_from_fname(fname)

        # ── Lookup prediksi ───────────────────────────────────────────
        row = _lookup(event_id)
        if row is None:
            saved_err += 1
            continue

        svm_label = row.get("SVM_Pred_Label", "N/A")
        svm_conf  = float(row.get("SVM_Confidence", 0.0))
        xgb_label = row.get("XGB_Pred_Label", "N/A")
        xgb_conf  = float(row.get("XGB_Confidence", 0.0))

        is_conflict = (svm_label != xgb_label)
        folder_label = xgb_label if use_xgb_for_folder else svm_label

        if is_conflict:
            save_subdir = os.path.join(root_out, "Conflict")
            wave_color  = CONFLICT_COLOR
            category    = "Conflict"
        else:
            save_subdir = os.path.join(root_out, "Agreed", folder_label)
            wave_color  = CLASS_COLORS.get(folder_label, DEFAULT_COLOR)
            category    = f"Agreed — {folder_label}"

        # ── Baca & preprocess ─────────────────────────────────────────
        try:
            try:
                st = read(filepath, format="MSEED")
            except Exception:
                st = read(filepath)
        except Exception as e:
            print(f"   [WARN] Gagal baca {fname}: {e}")
            saved_err += 1
            continue

        if len(st) == 0:
            saved_err += 1
            continue

        st.merge(fill_value=0)
        st_proc = _preprocess(st)
        if len(st_proc) == 0:
            saved_err += 1
            continue

        tr = st_proc[0]
        fs = tr.stats.sampling_rate

        # Ambil DISPLAY_DURATION detik dari tengah
        total_s   = len(tr.data)
        disp_s    = int(DISPLAY_DURATION * fs)
        if total_s > disp_s:
            mid       = total_s // 2
            start     = max(0, mid - disp_s // 2)
            data_disp = tr.data[start: start + disp_s].astype(float)
        else:
            data_disp = tr.data.astype(float)
        times = np.arange(len(data_disp)) / fs

        # ── Plot ──────────────────────────────────────────────────────
        fig, (ax_wave, ax_spec) = plt.subplots(1, 2, figsize=(14, 4))

        # Waveform
        ax_wave.plot(times, data_disp, color=wave_color,
                     linewidth=0.7, alpha=0.9)
        ax_wave.set_xlabel("Waktu (s)", fontsize=9)
        ax_wave.set_ylabel("Amplitudo (m/s)", fontsize=9)
        ax_wave.grid(True, alpha=0.25)
        ax_wave.spines["top"].set_visible(False)
        ax_wave.spines["right"].set_visible(False)
        ax_wave.margins(x=0)
        ax_wave.set_title(
            f"Event: {event_id}  |  Sta: {tr.stats.station}  "
            f"Ch: {tr.stats.channel}  [{DISPLAY_DURATION}s dari tengah]",
            fontsize=9, fontweight="bold", pad=4,
        )

        # Anotasi prediksi
        ax_wave.text(
            0.01, 0.97,
            f"SVM     → {svm_label}  (conf: {svm_conf:.3f})\n"
            f"XGBoost → {xgb_label}  (conf: {xgb_conf:.3f})",
            transform=ax_wave.transAxes, fontsize=9,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.92),
        )

        # Badge agree/conflict
        if is_conflict:
            badge_txt, badge_col = "✗ Conflict", "#c62828"
        else:
            badge_txt, badge_col = "✓ Agree",    "#2e7d32"
        ax_wave.text(
            0.99, 0.97, badge_txt,
            transform=ax_wave.transAxes, fontsize=8.5,
            ha="right", va="top", color=badge_col, fontweight="bold",
        )

        total_dur = total_s / fs
        ax_wave.text(
            0.99, 0.03,
            f"Total: {total_dur:.0f}s | SR: {fs:.0f} Hz",
            transform=ax_wave.transAxes, fontsize=7.5,
            ha="right", va="bottom", color="gray",
        )

        # Spektrum
        N       = len(data_disp)
        freqs   = np.fft.rfftfreq(N, d=1.0 / fs)
        fft_amp = np.abs(np.fft.rfft(data_disp))
        nyq_d   = min(fmax * 2.5, fs / 2 * 0.95)
        mask_f  = (freqs >= 0.5) & (freqs <= nyq_d)

        if mask_f.any() and np.any(fft_amp[mask_f] > 0):
            ax_spec.semilogy(freqs[mask_f], fft_amp[mask_f],
                             color=wave_color, linewidth=0.8, alpha=0.9)
        ax_spec.axvspan(fmin, fmax, alpha=0.10, color=wave_color,
                        label=f"Bandpass {fmin}–{fmax} Hz")
        ax_spec.axvline(fmin, color=wave_color, linestyle="--",
                        linewidth=0.9, alpha=0.7)
        ax_spec.axvline(fmax, color=wave_color, linestyle="--",
                        linewidth=0.9, alpha=0.7)
        ax_spec.set_xlabel("Frekuensi (Hz)", fontsize=9)
        ax_spec.set_ylabel("Amplitudo Spektral", fontsize=9)
        ax_spec.set_title(
            f"Spektrum — {tr.stats.station} [{DISPLAY_DURATION}s]",
            fontsize=9, fontweight="bold",
        )
        ax_spec.legend(fontsize=8, loc="upper right")
        ax_spec.grid(True, alpha=0.25, which="both")
        ax_spec.spines["top"].set_visible(False)
        ax_spec.spines["right"].set_visible(False)

        plt.tight_layout()

        # ── Simpan PNG ────────────────────────────────────────────────
        safe_event = event_id.replace("/", "_").replace("\\", "_")
        out_fname  = f"{safe_event}_{tr.stats.station}.png"
        out_path   = os.path.join(save_subdir, out_fname)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()

        saved_ok += 1
        if is_conflict:
            counter["Conflict"] += 1
        else:
            counter["Agreed"][folder_label] = \
                counter["Agreed"].get(folder_label, 0) + 1

        # Progress setiap 50 file
        if i % 50 == 0 or i == len(all_files):
            print(f"   [{i:>4}/{len(all_files)}] saved={saved_ok} "
                  f"skip/err={saved_err}")

    # ── Ringkasan ─────────────────────────────────────────────────────
    print(f"\n  ✅ Selesai — {saved_ok} waveform disimpan, "
          f"{saved_err} dilewati")
    print(f"  Agreed per kelas:")
    for cls, n in counter["Agreed"].items():
        print(f"    {cls:<15s}: {n:>4d} file")
    print(f"  Conflict       : {counter['Conflict']:>4d} file")
    print(f"  Output folder  : {root_out}")

def plot_prediction_distribution(results_df, class_names, output_dir, tag):
    """
    Visualisasi distribusi data prediksi (4 subplot):
    1. Bar chart count per kelas — SVM vs XGBoost side-by-side
    2. Pie chart proporsi — SVM
    3. Pie chart proporsi — XGBoost
    4. Stacked bar perbandingan SVM vs XGBoost per kelas (%)

    Output: prediction_distribution_{tag}.png
    """
    SVM_COLOR = "#4472C4"
    XGB_COLOR = "#ED7D31"
    n_classes = len(class_names)
    colors    = plt.cm.Set2(np.linspace(0, 0.85, n_classes))

    svm_counts = (
        results_df["SVM_Pred_Label"]
        .value_counts()
        .reindex(class_names, fill_value=0)
    )
    xgb_counts = (
        results_df["XGB_Pred_Label"]
        .value_counts()
        .reindex(class_names, fill_value=0)
    )
    n_total = len(results_df)
    x       = np.arange(n_classes)
    width   = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Distribusi Data Prediksi — {tag}",
        fontsize=14, fontweight="bold",
    )

    # ── [0,0] Bar chart SVM vs XGBoost ────────────────────────────────
    ax = axes[0, 0]
    b1 = ax.bar(x - width / 2, svm_counts.values, width,
                label="SVM", color=SVM_COLOR, zorder=3, edgecolor="white")
    b2 = ax.bar(x + width / 2, xgb_counts.values, width,
                label="XGBoost", color=XGB_COLOR, zorder=3, edgecolor="white")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            pct = 100 * h / n_total
            ax.annotate(
                f"{int(h)}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah Sampel", fontsize=10)
    ax.set_title("Distribusi Kelas — SVM vs XGBoost", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── [0,1] Pie SVM ─────────────────────────────────────────────────
    ax = axes[0, 1]
    nz = svm_counts.values > 0
    ax.pie(
        svm_counts.values[nz],
        labels=np.array(class_names)[nz],
        autopct="%1.1f%%",
        colors=colors[nz],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops={"fontsize": 9},
    )
    ax.set_title(f"Proporsi Prediksi SVM\n(n={n_total})",
                 fontsize=11, fontweight="bold")

    # ── [1,0] Pie XGBoost ─────────────────────────────────────────────
    ax = axes[1, 0]
    nz = xgb_counts.values > 0
    ax.pie(
        xgb_counts.values[nz],
        labels=np.array(class_names)[nz],
        autopct="%1.1f%%",
        colors=colors[nz],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops={"fontsize": 9},
    )
    ax.set_title(f"Proporsi Prediksi XGBoost\n(n={n_total})",
                 fontsize=11, fontweight="bold")

    # ── [1,1] Stacked bar % perbandingan ──────────────────────────────
    ax    = axes[1, 1]
    models_data = {
        "SVM"    : svm_counts.values / n_total * 100,
        "XGBoost": xgb_counts.values / n_total * 100,
    }
    model_labels = list(models_data.keys())
    bottoms      = np.zeros(len(model_labels))
    for i, cn in enumerate(class_names):
        vals = [models_data[m][i] for m in model_labels]
        bars = ax.bar(model_labels, vals, bottom=bottoms,
                      color=colors[i], label=cn,
                      edgecolor="white", linewidth=0.5)
        for j, (bar, v) in enumerate(zip(bars, vals)):
            if v > 3:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottoms[j] + v / 2,
                    f"{v:.1f}%",
                    ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color="white",
                )
        bottoms += np.array(vals)
    ax.set_ylabel("Proporsi (%)", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_title("Komposisi Kelas per Model (%)",
                 fontsize=11, fontweight="bold")
    ax.legend(
        loc="upper right", fontsize=9,
        bbox_to_anchor=(1.25, 1.0),
    )
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, f"prediction_distribution_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")


def plot_prediction_confidence_detail(results_df, class_names, output_dir, tag):
    """
    Visualisasi confidence & probabilitas prediksi — 3 baris × 2 kolom:

    [0,0] Violin SVM  per kelas        [0,1] Violin XGBoost per kelas
    [1,0] Heatmap rata-rata prob SVM   [1,1] Heatmap rata-rata prob XGBoost
    [2,0] Histogram confidence SVM     [2,1] Histogram confidence XGBoost
    """
    SVM_COLOR = "#4472C4"
    XGB_COLOR = "#ED7D31"
    n_classes = len(class_names)

    def _find_prob_col(df, model_name, class_name):
        for col in df.columns:
            col_low = col.lower()
            if "prob" in col_low and class_name.lower() in col_low:
                for mv in [
                    model_name.lower(),
                    model_name[:3].lower(),
                    model_name.replace("Boost", "").lower(),
                ]:
                    if col_low.startswith(mv):
                        return col
        return None

    fig, axes = plt.subplots(3, 2, figsize=(18, 20))
    fig.suptitle(
        f"Confidence & Probability Detail — {tag}",
        fontsize=14, fontweight="bold", y=1.01,
    )

    model_cfg = [
        ("SVM",     "SVM_Pred_Label", "SVM_Confidence", SVM_COLOR, 0),
        ("XGBoost", "XGB_Pred_Label", "XGB_Confidence", XGB_COLOR, 1),
    ]

    for model_name, pred_col, conf_col, color, col_idx in model_cfg:

        ax_viol = axes[0, col_idx]
        ax_heat = axes[1, col_idx]
        ax_hist = axes[2, col_idx]

        if pred_col not in results_df.columns:
            for ax in [ax_viol, ax_heat, ax_hist]:
                ax.text(
                    0.5, 0.5, f"Kolom {pred_col}\ntidak tersedia",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=10,
                )
                ax.set_xticks([]); ax.set_yticks([])
            continue

        cf = results_df[conf_col].dropna()

        # ── BARIS 0: Violin + scatter confidence per kelas ────────────
        data_per_class, labels_present = [], []
        for cn in class_names:
            sub = results_df[results_df[pred_col] == cn][conf_col].dropna()
            if len(sub) > 0:
                data_per_class.append(sub.values)
                labels_present.append(cn)

        if data_per_class:
            vp = ax_viol.violinplot(
                data_per_class,
                positions=range(len(data_per_class)),
                showmeans=True,
                showmedians=True,
            )
            for pc in vp["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.55)
            vp["cmeans"].set_color("red")
            vp["cmedians"].set_color("blue")

            rng = np.random.default_rng(42)
            for j, (vals, cn) in enumerate(zip(data_per_class, labels_present)):
                jitter = rng.uniform(-0.12, 0.12, len(vals))
                ax_viol.scatter(
                    np.full(len(vals), j) + jitter, vals,
                    alpha=0.25, s=8, color=color, zorder=2,
                )
                ax_viol.text(
                    j, min(1.13, max(vals) + 0.02),
                    f"μ={np.mean(vals):.2f}\nn={len(vals)}",
                    ha="center", va="bottom", fontsize=8,
                    color="darkred", fontweight="bold",
                )

        ax_viol.axhspan(0.8, 1.0, alpha=0.07, color="green")
        ax_viol.axhspan(0.0, 0.5, alpha=0.07, color="red")
        ax_viol.axhline(0.8, color="green", linestyle="--",
                        linewidth=1, alpha=0.7, label="High conf ≥0.8")
        ax_viol.axhline(0.5, color="red", linestyle="--",
                        linewidth=1, alpha=0.7, label="Low conf <0.5")
        ax_viol.set_xticks(range(len(labels_present)))
        ax_viol.set_xticklabels(labels_present, rotation=20,
                                 ha="right", fontsize=9)
        ax_viol.set_ylabel("Confidence (Max Probability)", fontsize=9)
        ax_viol.set_ylim(0.0, 1.18)
        ax_viol.set_title(
            f"{model_name} — Confidence per Kelas Prediksi",
            fontsize=11, fontweight="bold",
        )
        ax_viol.legend(fontsize=8, loc="lower right")
        ax_viol.grid(True, alpha=0.3, axis="y")
        ax_viol.spines["top"].set_visible(False)
        ax_viol.spines["right"].set_visible(False)

        # ── BARIS 1: Heatmap rata-rata probabilitas ───────────────────
        prob_map  = {cn: _find_prob_col(results_df, model_name, cn)
                     for cn in class_names}
        has_prob  = any(v is not None for v in prob_map.values())

        if has_prob:
            heatmap_data = np.zeros((n_classes, n_classes))
            row_counts   = np.zeros(n_classes, dtype=int)

            for i, pred_cls in enumerate(class_names):
                subset = results_df[results_df[pred_col] == pred_cls]
                row_counts[i] = len(subset)
                if len(subset) == 0:
                    continue
                for j, cn in enumerate(class_names):
                    col = prob_map.get(cn)
                    if col is not None:
                        heatmap_data[i, j] = subset[col].mean()

            im = ax_heat.imshow(
                heatmap_data, cmap="YlOrRd",
                vmin=0, vmax=1, aspect="auto",
            )
            plt.colorbar(im, ax=ax_heat, shrink=0.85, label="Mean Probability")
            ax_heat.set_xticks(range(n_classes))
            ax_heat.set_yticks(range(n_classes))
            ax_heat.set_xticklabels(class_names, rotation=30,
                                     ha="right", fontsize=8)
            ax_heat.set_yticklabels(
                [f"{cn}\n(n={row_counts[i]})"
                 for i, cn in enumerate(class_names)],
                fontsize=8,
            )
            ax_heat.set_xlabel("Probabilitas Kelas", fontsize=9)
            ax_heat.set_ylabel("Kelas Prediksi", fontsize=9)
            ax_heat.set_title(
                f"{model_name} — Rata-rata Probabilitas\n"
                f"(baris=kelas prediksi, kolom=prob kelas)",
                fontsize=11, fontweight="bold",
            )
            for i in range(n_classes):
                for j in range(n_classes):
                    v = heatmap_data[i, j]
                    if v > 0:
                        ax_heat.text(
                            j, i, f"{v:.2f}",
                            ha="center", va="center",
                            fontsize=9, fontweight="bold",
                            color="white" if v > 0.6 else "black",
                        )
        else:
            ax_heat.text(
                0.5, 0.5,
                "Kolom probabilitas per kelas\ntidak tersedia",
                ha="center", va="center",
                transform=ax_heat.transAxes, fontsize=10, color="gray",
            )
            ax_heat.set_xticks([]); ax_heat.set_yticks([])
            ax_heat.set_title(
                f"{model_name} — Rata-rata Probabilitas\n(tidak tersedia)",
                fontsize=11, fontweight="bold",
            )

        # ── BARIS 2: Histogram distribusi confidence ──────────────────
        ax_hist.hist(
            cf, bins=30, color=color, alpha=0.75,
            edgecolor="white", linewidth=0.5,
        )
        ax_hist.axvline(cf.mean(), color="red", linestyle="--",
                        linewidth=1.5, label=f"Mean={cf.mean():.3f}")
        ax_hist.axvline(cf.median(), color="blue", linestyle=":",
                        linewidth=1.5, label=f"Median={cf.median():.3f}")
        ax_hist.axvline(0.8, color="green", linestyle="--",
                        linewidth=1, alpha=0.7, label="Threshold 0.8")
        ax_hist.axvline(0.5, color="orange", linestyle="--",
                        linewidth=1, alpha=0.7, label="Threshold 0.5")
        ax_hist.set_xlabel("Confidence", fontsize=9)
        ax_hist.set_ylabel("Jumlah Sampel", fontsize=9)
        ax_hist.set_title(
            f"{model_name} — Distribusi Confidence",
            fontsize=11, fontweight="bold",
        )
        ax_hist.legend(fontsize=8)
        ax_hist.grid(True, alpha=0.3, axis="y")
        ax_hist.spines["top"].set_visible(False)
        ax_hist.spines["right"].set_visible(False)

        n_total = len(cf)
        n_high  = (cf >= 0.8).sum()
        n_med   = ((cf >= 0.5) & (cf < 0.8)).sum()
        n_low   = (cf < 0.5).sum()
        ax_hist.text(
            0.97, 0.97,
            f"High ≥0.8 : {n_high:4d} ({n_high/n_total*100:.1f}%)\n"
            f"Med 0.5–0.8: {n_med:4d} ({n_med/n_total*100:.1f}%)\n"
            f"Low  <0.5 : {n_low:4d} ({n_low/n_total*100:.1f}%)",
            transform=ax_hist.transAxes, fontsize=8.5,
            va="top", ha="right", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       edgecolor="#cccccc", alpha=0.9),
        )

    plt.tight_layout()
    path = os.path.join(output_dir, f"prediction_confidence_detail_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Plot: {path}")


def save_prediction_report(results_df, class_names, test_size, output_dir, tag):
    """
    Menyimpan laporan teks prediksi lengkap ke file .txt.

    Isi Laporan
    -----------
    - Header: model split, tanggal, jumlah sampel
    - Per model (SVM & XGBoost):
        * Distribusi prediksi per kelas + persentase
        * Confidence statistics (mean, median, std, min, max)
        * High / Low confidence rate
        * Classification report (hanya jika label aktual tersedia)
    - Agreement rate SVM vs XGBoost
    - Tabel per-sampel: Event | True | SVM_Pred | XGB_Pred | SVM_Conf | XGB_Conf | Agree

    Output: prediction_report_{tag}.txt
    """
    train_pct   = int(round((1 - test_size) * 100))
    test_pct    = int(round(test_size * 100))
    sep         = "=" * 72
    sep_thin    = "-" * 72
    n_samples   = len(results_df)
    has_true    = "True_Label" in results_df.columns
    agree_rate  = (results_df["SVM_Pred_Label"] == results_df["XGB_Pred_Label"]).mean()

    lines = [
        sep,
        "  SEISMIC EVENT CLASSIFICATION — PREDICTION REPORT",
        f"  Model Split    : {train_pct}% Train / {test_pct}% Test",
        f"  Tag            : {tag}",
        sep,
        f"  Generated      : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Total Sampel   : {n_samples}",
        f"  Classes        : {list(class_names)}",
        f"  Label Aktual   : {'Tersedia' if has_true else 'Tidak tersedia'}",
        "",
        f"  SVM–XGBoost Agreement Rate : {agree_rate * 100:.1f}%  "
        f"({int(agree_rate * n_samples)}/{n_samples} sampel)",
        "",
    ]

    for model_name, pred_col, conf_col in [
        ("SVM",     "SVM_Pred_Label", "SVM_Confidence"),
        ("XGBoost", "XGB_Pred_Label", "XGB_Confidence"),
    ]:
        dist      = results_df[pred_col].value_counts()
        conf_vals = results_df[conf_col]

        lines += [
            sep, f"  MODEL: {model_name}", sep, "",
            "  Distribusi Prediksi:", "  " + sep_thin,
        ]
        for cn in class_names:
            cnt = dist.get(cn, 0)
            pct = 100 * cnt / n_samples
            lines.append(f"    {cn:<20s}: {cnt:5d} ({pct:5.1f}%)")

        lines += [
            "",
            "  Confidence Statistics:", "  " + sep_thin,
            f"    Mean            : {conf_vals.mean():.4f}",
            f"    Median          : {conf_vals.median():.4f}",
            f"    Std             : {conf_vals.std():.4f}",
            f"    Min             : {conf_vals.min():.4f}",
            f"    Max             : {conf_vals.max():.4f}",
            f"    High Conf (≥0.8): {(conf_vals >= 0.8).sum():5d} "
            f"({(conf_vals >= 0.8).mean() * 100:.1f}%)",
            f"    Low  Conf (<0.5): {(conf_vals < 0.5).sum():5d} "
            f"({(conf_vals < 0.5).mean() * 100:.1f}%)",
            "",
        ]

        if has_true and "True_Label_Enc" in results_df.columns:
            y_true  = results_df["True_Label_Enc"].values
            pred_enc_col = "SVM_Pred_Enc" if model_name == "SVM" else "XGB_Pred_Enc"
            y_pred  = results_df[pred_enc_col].values
            lines  += ["  Evaluasi vs Label Aktual:", "  " + sep_thin]
            report_lines = classification_report(
                y_true, y_pred, target_names=class_names, digits=3
            ).splitlines()
            lines += ["  " + ln for ln in report_lines]
            lines.append("")

    # ── Tabel per-sampel ──
    lines += [sep, "  PER-SAMPLE PREDICTIONS", sep, ""]
    col_w  = 26
    header = (
        f"  {'Event':<{col_w}}"
        f"{'True':<14}"
        f"{'SVM_Pred':<16}"
        f"{'XGB_Pred':<16}"
        f"{'SVM_Conf':>10}"
        f"{'XGB_Conf':>10}"
        f"{'Agree':>7}"
    )
    lines.append(header)
    lines.append("  " + sep_thin)

    for _, row in results_df.iterrows():
        event    = str(row.get("Event", ""))[:col_w - 1]
        true_lbl = str(row.get("True_Label", "N/A"))[:12]
        svm_lbl  = str(row["SVM_Pred_Label"])[:14]
        xgb_lbl  = str(row["XGB_Pred_Label"])[:14]
        svm_conf = f"{row['SVM_Confidence']:.3f}"
        xgb_conf = f"{row['XGB_Confidence']:.3f}"
        agree    = "OK" if row["SVM_Pred_Label"] == row["XGB_Pred_Label"] else "--"
        lines.append(
            f"  {event:<{col_w}}"
            f"{true_lbl:<14}"
            f"{svm_lbl:<16}"
            f"{xgb_lbl:<16}"
            f"{svm_conf:>10}"
            f"{xgb_conf:>10}"
            f"{agree:>7}"
        )

    lines += ["", sep, "  END OF REPORT", sep]

    report_path = os.path.join(output_dir, f"prediction_report_{tag}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"   Report: {report_path}")


def run_prediction(pred_input, model_output, output_plots,
                   station_coords=None, tag="", random_state=42):
    
    print()
    print("=" * 60)
    print(f"TAHAP 4: PREDIKSI  [{tag}]")
    print("=" * 60)
    os.makedirs(output_plots, exist_ok=True)

    # ── 1. Load model ─────────────────────────────────────────────────
    model_path = os.path.join(model_output, "seismic_models.joblib")
    if not os.path.exists(model_path):
        print(f"  [ERROR] Model tidak ditemukan: {model_path}")
        print("  Pastikan --mode all_splits sudah dijalankan terlebih dahulu.")
        sys.exit(1)

    saved       = joblib.load(model_path)
    le          = saved["label_encoder"]
    num_cols    = saved["feature_cols"]
    svm_best    = saved["svm_best"]
    xgb_best    = saved["xgb_best"]
    test_size   = saved.get("test_size", TEST_SIZE)
    class_names = le.classes_

    # ── DETEKSI OTOMATIS: apakah model ini pakai FK atau tidak? ───────
    # feature_cols yang tersimpan di model adalah sumber kebenaran —
    # jika tidak mengandung 'Back_Azimuth', berarti model _no_fk (11 fitur)
    FK_COLS  = ["Back_Azimuth", "Slowness", "Beam_Power"]
    use_fk   = any(c in num_cols for c in FK_COLS)
    print(f"  Model         : {model_path}")
    print(f"  Fitur model   : {len(num_cols)} kolom | FK: {'✅ Ya' if use_fk else '❌ Tidak (no_fk)'}")
    print(f"  Kelas         : {list(class_names)}")

    # ── 2. Load / Ekstraksi fitur dari input ──────────────────────────
    tmp_csv = os.path.join(output_plots, "_pred_features_tmp.csv")

    if os.path.isfile(pred_input) and pred_input.lower().endswith(".csv"):
        # Input sudah CSV — langsung pakai
        df_raw = pd.read_csv(pred_input)
        print(f"  Input CSV: {pred_input} ({len(df_raw)} baris)")

    elif os.path.isdir(pred_input):
        if station_coords is None:
            station_coords = DEFAULT_STATION_COORDS

        has_label_subfolders = any(
            os.path.isdir(os.path.join(pred_input, lbl))
            for lbl in VALID_LABELS
        )

        if has_label_subfolders:
            # Ada subfolder label → pakai run_feature_extraction (dengan/tanpa FK)
            if use_fk:
                df_raw = run_feature_extraction(
                    data_dir     = pred_input,
                    output_csv   = tmp_csv,
                    station_coords = station_coords,
                    valid_labels = list(class_names),
                )
            else:
                # Model no_fk → ekstrak tanpa FK, lalu drop kolom FK jika ada
                df_raw = run_feature_extraction(
                    data_dir     = pred_input,
                    output_csv   = tmp_csv,
                    station_coords = station_coords,
                    valid_labels = list(class_names),
                )
                # Drop kolom FK jika ikut terekstrak
                df_raw = df_raw.drop(columns=[c for c in FK_COLS if c in df_raw.columns],
                                     errors="ignore")
        else:
            # Flat folder → pakai run_feature_extraction_predict
            df_raw = run_feature_extraction_predict(
                data_dir     = pred_input,
                output_csv   = tmp_csv,
                station_coords = station_coords,
                already_cut  = True,
            )
            if df_raw is not None and not df_raw.empty:
                if use_fk:
                    # Model pakai FK tapi ekstraksi predict mungkin hasilkan nan
                    # → pastikan kolom FK ada (sudah ada dari run_feature_extraction_predict)
                    pass
                else:
                    # Model no_fk → drop kolom FK
                    df_raw = df_raw.drop(
                        columns=[c for c in FK_COLS if c in df_raw.columns],
                        errors="ignore"
                    )
    else:
        df_raw = pd.read_csv(pred_input)
        print(f"  Input fallback CSV: {pred_input} ({len(df_raw)} baris)")

    # ── Guard: cek data ada ───────────────────────────────────────────
    if df_raw is None or len(df_raw) == 0:
        print("\n  [ERROR] Tidak ada data yang berhasil diekstrak dari input.")
        return None

    # ── 3. Cek kolom fitur — gunakan reindex agar tidak error ─────────
    missing = [c for c in num_cols if c not in df_raw.columns]
    if missing:
        print(f"  [WARN] Kolom berikut tidak ada di input, diisi 0: {missing}")
        # Jangan sys.exit — gunakan reindex dengan fillvalue=0
        # agar pipeline tetap jalan (model akan handle dengan nilai 0)

    X_pred      = df_raw.reindex(columns=num_cols, fill_value=0.0)
    event_names = df_raw["Event"].tolist() if "Event" in df_raw.columns \
                  else [f"Sample_{i}" for i in range(len(df_raw))]
    has_true    = "Label" in df_raw.columns and \
                  df_raw["Label"].isin(le.classes_).all()
    y_true      = le.transform(df_raw["Label"]) if has_true else None

    print(f"  Jumlah sampel : {len(X_pred)}")
    print(f"  Label aktual  : {'Tersedia' if has_true else 'Tidak tersedia'}")
    print()

    # 3. Prediksi
    svm_pred_enc = svm_best.predict(X_pred)
    svm_prob     = svm_best.predict_proba(X_pred)
    xgb_pred_enc = xgb_best.predict(X_pred)
    xgb_prob     = xgb_best.predict_proba(X_pred)

    svm_pred_lbl = le.inverse_transform(svm_pred_enc)
    xgb_pred_lbl = le.inverse_transform(xgb_pred_enc)
    svm_conf     = np.max(svm_prob, axis=1)
    xgb_conf     = np.max(xgb_prob, axis=1)

    # 4. Susun DataFrame hasil
    results = {
        "Event"          : event_names,
        "SVM_Pred_Label" : svm_pred_lbl,
        "SVM_Pred_Enc"   : svm_pred_enc,
        "SVM_Confidence" : np.round(svm_conf, 4),
        "XGB_Pred_Label" : xgb_pred_lbl,
        "XGB_Pred_Enc"   : xgb_pred_enc,
        "XGB_Confidence" : np.round(xgb_conf, 4),
    }
    for i, cn in enumerate(class_names):
        results[f"SVM_Prob_{cn}"] = np.round(svm_prob[:, i], 4)
        results[f"XGB_Prob_{cn}"] = np.round(xgb_prob[:, i], 4)
    if has_true:
        results["True_Label"]     = le.inverse_transform(y_true)
        results["True_Label_Enc"] = y_true

    results_df = pd.DataFrame(results)

    # 5. Simpan CSV
    csv_path = os.path.join(output_plots, f"prediction_results_{tag}.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  CSV hasil    : {csv_path}")

    # Ringkasan konsol
    n         = len(results_df)
    agreement = (results_df["SVM_Pred_Label"] == results_df["XGB_Pred_Label"]).sum()
    print(f"\n  Agreement (SVM == XGBoost) : {agreement}/{n} ({agreement/n*100:.1f}%)")
    print(f"  SVM  mean confidence       : {svm_conf.mean():.4f}")
    print(f"  XGB  mean confidence       : {xgb_conf.mean():.4f}")
    print()

    # 6. Plot
    print("  Membuat plot prediksi...")
    plot_prediction_overview(results_df, class_names, output_plots, tag)

    # ── Baru: distribusi detail ──────────────────────────────────────
    plot_prediction_distribution(
        results_df, class_names, output_plots, tag,
    )

    # ── Baru: confidence detail ──────────────────────────────────────
    plot_prediction_confidence_detail(
        results_df, class_names, output_plots, tag,
    )

    # ── Lama: confidence ringkasan ───────────────────────────────────
    plot_prediction_confidence(results_df, class_names, output_plots, tag)

    plot_prediction_per_sample(
        results_df, class_names, "SVM", output_plots, tag,
    )
    plot_prediction_per_sample(
        results_df, class_names, "XGBoost", output_plots, tag,
    )

    if has_true:
        plot_prediction_accuracy_vs_true(
            results_df, class_names, output_plots, tag,
        )

    # ── Baru: waveform per kelas ─────────────────────────────────────
    # Hanya jika pred_input adalah folder .mseed
    # BARU — sesuai signature fungsi versi terbaru
    if os.path.isdir(pred_input):
        print("  Membuat plot waveform contoh (5 random)...")
        plot_prediction_waveform_examples(
            results_df=results_df,
            data_dir=pred_input,
            class_names=class_names,
            output_dir=output_plots,
            tag=tag,
            n_samples=5,
            random_state=42,
        )
        # Simpan semua waveform ke subfolder per kelas
        print("\n Menyimpan semua waveform individu...")
        save_all_waveforms(
            results_df   = results_df,
            data_dir     = pred_input,
            class_names  = class_names,
            output_dir   = output_plots,
            tag          = tag,
            paz          = _DEFAULT_PAZ,
            prefilter    = _PREFILTER,
            target_fs    = _TARGET_FS,
            fmin         = _FMIN,
            fmax         = _FMAX,
        )

    # 7. Report
    print("  Menyimpan prediction report (.txt)...")
    save_prediction_report(results_df, class_names, test_size, output_plots, tag)

    # ── Baru: report lengkap ─────────────────────────────────────────
    # save_prediction_report_full(
    #     results_df=results_df,
    #     class_names=class_names,
    #     test_size=test_size,
    #     output_dir=output_plots,
    #     tag=tag,
    # )

    print(f"\n✅ Prediksi selesai — output di: {output_plots}")
    return results_df


def plot_prediction_cross_split(df_summary, output_dir):
    """
    Plot perbandingan hasil prediksi lintas semua skenario split:
      [0,0] Agreement rate SVM vs XGBoost per split
      [0,1] Mean confidence per split per model
      [1,0] High confidence rate (>0.8) per split
      [1,1] Distribusi prediksi per kelas — stacked bar XGBoost

    Output: prediction_summary_chart.png
    """
    if df_summary is None or len(df_summary) == 0:
        print("  [WARN] plot_prediction_cross_split: df_summary kosong, skip.")
        return

    # Kolom Pred_<ClassName> → label kelas
    pred_pct_cols = [c for c in df_summary.columns
                     if c.startswith("Pred_") and c.endswith("%") is False]
    class_labels  = [c.replace("Pred_", "") for c in pred_pct_cols]

    splits       = df_summary["Split"].unique()
    models       = df_summary["Model"].unique() if "Model" in df_summary.columns else ["SVM", "XGBoost"]
    model_colors = {"SVM": "#4472C4", "XGBoost": "#ED7D31"}

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Perbandingan Prediksi Lintas Skenario Split",
                 fontsize=13, fontweight="bold")

    # ── [0,0] Agreement Rate ──────────────────────────────────────────
    ax = axes[0, 0]
    df_agree = df_summary[df_summary["Model"] == "SVM"][
        ["Split", "AgreementRate"]].reset_index(drop=True)
    xpos = np.arange(len(df_agree))
    bars = ax.bar(xpos, df_agree["AgreementRate"] * 100,
                  color="#2ecc71", edgecolor="gray", linewidth=0.5, zorder=3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels(df_agree["Split"].values, rotation=20,
                       ha="right", fontsize=8)
    ax.set_ylabel("Agreement Rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("SVM/XGBoost Agreement Rate per Split",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── [0,1] Mean Confidence ─────────────────────────────────────────
    ax = axes[0, 1]
    for model_name in models:
        dfm = df_summary[df_summary["Model"] == model_name]
        if dfm.empty or "MeanConf" not in dfm.columns:
            continue
        ax.plot(dfm["Split"].values, dfm["MeanConf"].values,
                "o-", color=model_colors.get(model_name, "gray"),
                linewidth=2, markersize=7, label=model_name)
        for xval, yval in zip(dfm["Split"].values, dfm["MeanConf"].values):
            ax.annotate(f"{yval:.3f}", xy=(xval, yval),
                        xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8.5)
    ax.set_ylabel("Mean Confidence")
    ax.set_title("Mean Confidence per Split per Model",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── [1,0] High Confidence Rate ────────────────────────────────────
    ax = axes[1, 0]
    x    = np.arange(len(splits))
    wdth = 0.35
    for i, model_name in enumerate(models):
        dfm  = df_summary[df_summary["Model"] == model_name].reset_index(drop=True)
        if dfm.empty or "HighConfRate" not in dfm.columns:
            continue
        bars = ax.bar(x + (i - 0.5) * wdth,
                      dfm["HighConfRate"] * 100, wdth,
                      label=model_name,
                      color=model_colors.get(model_name, "gray"),
                      zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("High Confidence Rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("High Confidence Rate (>0.8) per Split",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── [1,1] Distribusi kelas per split — stacked bar XGBoost ────────
    ax = axes[1, 1]
    if pred_pct_cols:
        df_xgb    = df_summary[df_summary["Model"] == "XGBoost"].reset_index(drop=True)
        cls_cols  = plt.cm.Set2(np.linspace(0, 0.85, len(class_labels)))
        bottoms   = np.zeros(len(df_xgb))
        for i, (col, lbl) in enumerate(zip(pred_pct_cols, class_labels)):
            if col in df_xgb.columns:
                vals = df_xgb[col].values
                ax.bar(range(len(df_xgb)), vals, bottom=bottoms,
                       color=cls_cols[i], label=lbl,
                       edgecolor="white", linewidth=0.3)
                bottoms += vals
        ax.set_xticks(range(len(df_xgb)))
        ax.set_xticklabels(df_xgb["Split"].values, rotation=20,
                           ha="right", fontsize=8)
        ax.set_ylabel("Proporsi Prediksi (%)")
        ax.set_title("Distribusi Prediksi per Kelas per Split (XGBoost)",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        axes[1, 1].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "prediction_summary_chart.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Cross-split summary chart: {path}")


def run_all_predictions(
    pred_input,
    base_model_output,
    base_output_plots,
    station_coords=None,
    splits=None,
    random_state=42,
):
    """
    Menjalankan prediksi untuk SEMUA sub-folder model yang ditemukan
    di base_model_output secara otomatis.

    Perubahan dari versi lama
    -------------------------
    Versi lama hardcode suffix '_no_fk' sehingga hanya memproses
    split_XX_YY_no_fk. Versi ini mendeteksi otomatis semua sub-folder
    yang berisi seismic_models.joblib — mendukung:
      - split_60_40, split_60_40_no_fk
      - split_70_30, split_70_30_no_fk
      - split_80_20, split_80_20_no_fk
      - split_90_10, split_90_10_no_fk
      - format lain apapun selama ada seismic_models.joblib di dalamnya

    Parameter
    ---------
    pred_input        : str   — CSV fitur atau folder .mseed data prediksi.
    base_model_output : str   — Folder INDUK yang berisi semua sub-folder model.
    base_output_plots : str   — Folder induk output prediksi.
    station_coords    : dict  — Koordinat stasiun (perlu jika input .mseed).
    splits            : list[str] | None
                        Daftar nama sub-folder spesifik yang ingin diproses.
                        None = deteksi otomatis semua sub-folder.
    random_state      : int   — Seed reproducibility.

    Struktur Output
    ---------------
    base_output_plots/
    └── prediction/
        ├── split_60_40/          ← hasil predict model split_60_40
        ├── split_60_40_no_fk/    ← hasil predict model split_60_40_no_fk
        ├── split_70_30/
        ├── split_70_30_no_fk/
        ├── ...
        ├── prediction_summary_all_splits.csv
        └── prediction_summary_chart.png
    """
    print()
    print("=" * 58)
    print("PREDIKSI — SEMUA SKENARIO MODEL")
    print("=" * 58)
    print(f"  Input prediksi : {pred_input}")
    print(f"  Model base dir : {base_model_output}")
    print()

    # ── Deteksi sub-folder otomatis ───────────────────────────────────
    if splits is None:
        splits = sorted([
            d for d in os.listdir(base_model_output)
            if os.path.isdir(os.path.join(base_model_output, d))
            and os.path.exists(
                os.path.join(base_model_output, d, "seismic_models.joblib")
            )
        ])

    if not splits:
        print(f"  [ERROR] Tidak ada sub-folder model ditemukan di: {base_model_output}")
        print("  Pastikan setiap sub-folder berisi seismic_models.joblib")
        return None

    print(f"  Ditemukan {len(splits)} model: {splits}")
    print()

    pred_base_dir = os.path.join(base_output_plots, "prediction")
    os.makedirs(pred_base_dir, exist_ok=True)

    summary_rows = []
    all_results  = {}

    for split_tag in splits:
        model_dir  = os.path.join(base_model_output, split_tag)
        plots_dir  = os.path.join(pred_base_dir, split_tag)
        model_path = os.path.join(model_dir, "seismic_models.joblib")

        # Sudah diverifikasi saat deteksi, tapi double-check
        if not os.path.exists(model_path):
            print(f"  [SKIP] {split_tag}: seismic_models.joblib tidak ditemukan.")
            continue

        os.makedirs(plots_dir, exist_ok=True)
        print(f"  Skenario: {split_tag}")

        results_df = run_prediction(
            pred_input   = pred_input,
            model_output = model_dir,
            output_plots = plots_dir,
            station_coords = station_coords,
            tag          = split_tag,
            random_state = random_state,
        )

        if results_df is None or len(results_df) == 0:
            print(f"  [SKIP] {split_tag}: tidak ada hasil prediksi.")
            continue

        all_results[split_tag] = results_df

        # ── Kumpulkan metrik ringkasan dengan nama kolom yang aman ─────
        # Deteksi nama kolom prediksi secara fleksibel
        svm_pred_col = next(
            (c for c in results_df.columns
             if "svm" in c.lower() and "pred" in c.lower() and "enc" not in c.lower()
             and "prob" not in c.lower()),
            None
        )
        xgb_pred_col = next(
            (c for c in results_df.columns
             if ("xgb" in c.lower() or "xgboost" in c.lower())
             and "pred" in c.lower() and "enc" not in c.lower()
             and "prob" not in c.lower()),
            None
        )
        svm_conf_col = next(
            (c for c in results_df.columns
             if "svm" in c.lower() and "conf" in c.lower()),
            None
        )
        xgb_conf_col = next(
            (c for c in results_df.columns
             if ("xgb" in c.lower() or "xgboost" in c.lower())
             and "conf" in c.lower()),
            None
        )

        if svm_pred_col is None or xgb_pred_col is None:
            print(f"  [WARN] {split_tag}: kolom prediksi tidak ditemukan "
                  f"di DataFrame ({list(results_df.columns)[:8]}...), skip summary.")
            continue

        n         = len(results_df)
        agreement = (results_df[svm_pred_col] == results_df[xgb_pred_col]).mean()

        # Load class names dari model untuk proporsi per kelas
        model_path = os.path.join(model_dir, "seismic_models.joblib")
        saved_mdl  = joblib.load(model_path)
        class_names_local = saved_mdl["label_encoder"].classes_
        test_size_local   = saved_mdl.get("test_size", TEST_SIZE)

        for model_name, pred_col, conf_col in [
            ("SVM",     svm_pred_col, svm_conf_col),
            ("XGBoost", xgb_pred_col, xgb_conf_col),
        ]:
            row = {
                "Split":        split_tag,
                "Model":        model_name,
                "NSamples":     n,
                "AgreementRate": round(agreement, 4),
                "MeanConf":     round(results_df[conf_col].mean(), 4)
                                if conf_col else 0.0,
                "MedianConf":   round(results_df[conf_col].median(), 4)
                                if conf_col else 0.0,
                "HighConfRate": round((results_df[conf_col] > 0.8).mean(), 4)
                                if conf_col else 0.0,
            }
            dist = results_df[pred_col].value_counts(normalize=True)
            for cn in class_names_local:
                row[f"Pred_{cn}"] = round(dist.get(cn, 0) * 100, 1)
            summary_rows.append(row)

        print(f"  Selesai {split_tag}")

    if not summary_rows:
        print("  [WARN] Tidak ada hasil prediksi. Cek folder model.")
        return None

    # ── Ringkasan CSV + chart ─────────────────────────────────────────
    df_summary   = pd.DataFrame(summary_rows)
    summary_path = os.path.join(pred_base_dir, "prediction_summary_all_splits.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"\n✅ Summary CSV  : {summary_path}")

    plot_prediction_cross_split(df_summary, pred_base_dir)

    return df_summary


def parse_args():
    """
    Mendefinisikan dan mem-parsing argumen command-line untuk pipeline seismik.

    Argumen
    -------
    --mode           : (wajib) Tahap pipeline.
                       Pilihan: extract | train | evaluate | all
    --data_dir       : Folder MiniSEED. Wajib untuk mode extract/all.
    --output_csv     : Path CSV fitur (output extract / input train & evaluate).
                       Default: ./output/features.csv
    --model_output   : Folder model .joblib. Default: ./models
    --output_plots   : Folder plot evaluasi.   Default: ./plots
    --test_size      : Proporsi data test [0.0–1.0]. Default: 0.4
    --random_state   : Random seed. Default: 42
    --station_coords : Koordinat stasiun (JSON string atau path .json).
                       Format: '{"KODE": [lat, lon], ...}'
    --labels         : Daftar label kelas valid (nama subfolder).
                       Default: Multiphase Rockfall VTB Regional_Earthquake

    Contoh Penggunaan
    -----------------
    # One-click full pipeline:
    python "machine learning 9des.py" --mode all \\
        --data_dir /data/mseed \\
        --output_csv /output/features.csv \\
        --model_output /models \\
        --output_plots /plots

    # Hanya ekstraksi fitur:
    python "machine learning 9des.py" --mode extract \\
        --data_dir /data/mseed --output_csv /output/features.csv

    # Dengan koordinat stasiun custom:
    python "machine learning 9des.py" --mode all --data_dir /data \\
        --output_csv /output/features.csv \\
        --station_coords '{"STAT1": [-7.5, 110.4]}'
    """
    parser = argparse.ArgumentParser(
        description="Seismic Event Classification Pipeline (SVM + XGBoost)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=parse_args.__doc__,
    )
    parser.add_argument(
        "--mode", required=True,
        choices=["extract", "train", "evaluate", "all", "all_splits", "predict", "predict_all", "blind_test", "blind_new", "blind_new_all"],  
        help="Tahap pipeline: extract | train | evaluate | all | all_splits | predict | predict_all | blind_test | blind_new | blind_new_all",
    )
    parser.add_argument(
        "--data_dir", default=None,
        help="Folder MiniSEED (subfolder berlabel). Wajib untuk mode extract/all.",
    )
    parser.add_argument(
        "--output_csv", default="./machine learning 9des/output/features.csv",
        help="Path file CSV fitur. Default: ./output/features.csv",
    )
    parser.add_argument(
        "--model_output", default="./machine learning 9des/models",
        help="Folder model .joblib. Default: ./models",
    )
    parser.add_argument(
        "--output_plots", default="./machine learning 9des/output/plots",
        help="Folder plot evaluasi. Default: ./plots",
    )
    parser.add_argument(
        "--test_size", type=float, default=0.4,
        help="Proporsi data test (0–1). Default: 0.4",
    )
    parser.add_argument(
        "--random_state", type=int, default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--station_coords", default=None,
        help='Koordinat stasiun. JSON string atau path .json. Format: {"KODE": [lat, lon]}',
    )
    parser.add_argument(
        "--labels", nargs="+", default=VALID_LABELS,
        help=f"Nama subfolder label kelas. Default: {VALID_LABELS}",
    )
    parser.add_argument(
        "--pred_input", default=None,
        help=(
            "Input data untuk prediksi. "
            "Bisa berupa path file .csv (fitur) atau folder .mseed. "
            "Wajib untuk mode predict / predict_all."
        ),
    )
    parser.add_argument(
        "--blind_size", type=float, default=0.15,
        help="Proporsi data untuk blind test (0–1). Default: 0.15",
    )
    parser.add_argument(
        "--blind_seed", type=int, default=99,
        help="Random seed blind test (harus BERBEDA dari --random_state). Default: 99",
    )
    parser.add_argument(
        "--has_labels", action="store_true", default=False,
        help="Gunakan flag ini jika data baru punya subfolder label.",
    )
    parser.add_argument(
        "--already_cut", action="store_true", default=True,
        help="True jika data .mseed sudah dipotong per event (default: True).",
    )
    return parser.parse_args()


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    """
    Entry point utama — mengorkestrasi seluruh pipeline sesuai argumen --mode.

    Mode Eksekusi
    -------------
    all      : extract → train/evaluate split 60:40, 70:30, 80:20, 90:10
    all_splits : gunakan CSV yang ada atau ekstrak jika --data_dir diberikan, lalu jalankan semua split
    extract  : hanya baca .mseed → ekstrak fitur → simpan CSV
    train    : hanya load CSV → latih SVM & XGBoost → simpan model
    evaluate : hanya load model → evaluasi → simpan semua plot
    blind_test : hanya load data blind → evaluasi → simpan semua plot
    """
    args = parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║   Seismic Event Classification Pipeline 2026    ║")
    print("╚══════════════════════════════════════════════════╝")
    print(f"  Mode       : {args.mode.upper()}")
    print(f"  Output CSV : {args.output_csv}")
    print(f"  Models dir : {args.model_output}")
    print(f"  Plots dir  : {args.output_plots}")
    print()

    station_coords = load_station_coords(args.station_coords)

    # Mode extract: hanya ekstraksi fitur.
    if args.mode == "extract":
        if args.data_dir is None:
            print("[ERROR] --data_dir wajib untuk mode extract.")
            sys.exit(1)
        run_feature_extraction(
            data_dir=args.data_dir,
            output_csv=args.output_csv,
            station_coords=station_coords,
            valid_labels=args.labels,
        )

    # Mode all dan all_splits: satu kali panggil untuk ekstraksi (bila data_dir
    # diberikan), lalu menjalankan split 60:40, 70:30, 80:20, dan 90:10.
    # Pada setiap split, SMOTE dan hyperparameter tuning berlangsung hanya
    # pada training folds di dalam imblearn Pipeline/GridSearchCV.
    if args.mode in ("all", "all_splits"):
        if args.mode == "all" and args.data_dir is None:
            print("[ERROR] --data_dir wajib untuk mode all karena mode ini "
                  "menjalankan ekstraksi fitur dan semua skenario split.")
            sys.exit(1)

        if args.data_dir is not None:
            print()
            print("=" * 60)
            print("EKSTRAKSI FITUR SEBELUM SEMUA SKENARIO SPLIT")
            print("=" * 60)
            run_feature_extraction(
                data_dir=args.data_dir,
                output_csv=args.output_csv,
                station_coords=station_coords,
                valid_labels=args.labels,
            )

        if not os.path.isfile(args.output_csv):
            print(f"[ERROR] CSV fitur tidak ditemukan: {args.output_csv}")
            print("Berikan --data_dir untuk ekstraksi atau gunakan CSV yang sudah ada.")
            sys.exit(1)

        run_all_splits(
            output_csv=args.output_csv,
            base_model_output=args.model_output,
            base_output_plots=args.output_plots,
            random_state=args.random_state,
            splits=[0.4, 0.3, 0.2, 0.1],
        )

    # Mode train/evaluate tetap tersedia untuk satu split atau evaluasi terpisah.
    if args.mode == "train":
        run_training(
            output_csv=args.output_csv,
            model_output=args.model_output,
            test_size=args.test_size,
            random_state=args.random_state,
        )

    if args.mode == "evaluate":
        run_evaluation(
            output_csv=args.output_csv,
            model_output=args.model_output,
            output_plots=args.output_plots,
            random_state=args.random_state,
        )

    if args.mode in ("predict", "predict_all"):
        if args.pred_input is None:
            print("[ERROR] --pred_input wajib untuk mode predict / predict_all.")
            sys.exit(1)

    if args.mode == "predict":
        # Gunakan --model_output langsung sebagai folder model
        # (tidak perlu ditambah suffix apapun)
        run_prediction(
            pred_input    = args.pred_input,
            model_output  = args.model_output,   # ← langsung, tanpa tambahan suffix
            output_plots  = args.output_plots,
            station_coords = station_coords,
            tag           = os.path.basename(args.model_output.rstrip("/\\")),
            random_state  = args.random_state,
        )

    if args.mode == "predict_all":
        run_all_predictions(
            pred_input        = args.pred_input,
            base_model_output = args.model_output,   # ← folder INDUK
            base_output_plots = args.output_plots,
            station_coords    = station_coords,
            random_state      = args.random_state,
        )

    if args.mode == "blind_test":
        run_blind_test(
            output_csv   = args.output_csv,
            model_output = args.model_output,
            output_plots = args.output_plots,
            blind_size   = args.blind_size,
            random_state = args.blind_seed,  # pakai seed berbeda!
        )

    if args.mode == "blind_new":
        if args.pred_input is None:
            print("[ERROR] --pred_input wajib untuk mode blind_new.")
            sys.exit(1)
        run_blind_test_new_data(
            pred_input     = args.pred_input,
            model_output   = args.model_output,
            output_plots   = args.output_plots,
            station_coords = station_coords,
            has_labels     = args.has_labels,
            already_cut    = args.already_cut,
            random_state   = args.random_state,
        )

    if args.mode == "blind_new_all":
        if args.pred_input is None:
            print("[ERROR] --pred_input wajib untuk mode blind_new_all.")
            sys.exit(1)
        run_blind_new_all(
            pred_input        = args.pred_input,
            base_model_output = args.model_output,
            base_output_plots = args.output_plots,
            station_coords    = station_coords,
            has_labels        = args.has_labels,
            already_cut       = args.already_cut,
            random_state      = args.random_state,
        )

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║               ✅ PIPELINE SELESAI                ║")
    print("╚══════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()

# Langkah 1 — ekstraksi fitur (sekali saja)
# python seismic_classification_new.py --mode extract --data_dir ./dataset_event --output_csv ./output/features.csv

# Langkah 2 — loop semua skenario split (otomatis 60/40, 70/30, 80/20)
# python seismic_classification_new.py --mode all_splits --output_csv ./output/features.csv --model_output ./models --output_plots ./output/plots
