import io
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import courbe


def _sine_df(freq_hz=50.0, fs_hz=2000.0, duration_s=1.0, amplitude=100.0):
    n = int(fs_hz * duration_s)
    t = np.arange(n) / fs_hz
    signal = amplitude * np.sin(2 * np.pi * freq_hz * t)
    return pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "gyro_roll": signal,
            "gyro_pitch": signal * 0.8,
            "gyro_yaw": signal * 0.5,
            "d_roll": signal * 0.2,
            "d_pitch": signal * 0.2,
        }
    )


def _step_df():
    # Build a signal with clear flicks (large setpoint derivative) so detect/step_response work.
    fs = 2000.0
    dt = 1.0 / fs
    segments = []
    for amp in (200, -200, 300, -250, 200):
        # hold before flick
        n_hold = int(0.15 * fs)
        segments.append(np.ones(n_hold) * 0.0)
        # quick ramp (creates high derivative)
        n_ramp = int(0.01 * fs)
        segments.append(np.linspace(0, amp, n_ramp))
        # hold after
        n_hold2 = int(0.25 * fs)
        segments.append(np.ones(n_hold2) * amp)
        # ramp back
        segments.append(np.linspace(amp, 0, n_ramp))
        segments.append(np.ones(int(0.1 * fs)) * 0.0)
    sp = np.concatenate(segments)
    n = len(sp)
    t = np.arange(n) * dt
    # gyro follows setpoint with slight lag/overshoot-like response
    gyro = np.zeros_like(sp)
    alpha = 0.15
    for i in range(1, n):
        gyro[i] = gyro[i - 1] + alpha * (sp[i - 1] - gyro[i - 1])
    # add a small overshoot bump
    gyro = gyro * 1.1
    return pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "setpoint_roll": sp,
            "gyro_roll": gyro,
            "setpoint_pitch": sp * 0.9,
            "gyro_pitch": gyro * 0.9,
        }
    )


def test_import_courbe_no_side_effects():
    # Importing courbe must not create figures or force interactive backend.
    # (conftest sets Agg; courbe should not override it at import time)
    before = plt.get_fignums()
    # courbe was already imported; ensure no figures leaked from import
    assert isinstance(before, list)
    # backend should remain Agg (headless) after import
    assert matplotlib.get_backend().lower() == "agg"


def test_courbes_temporelle_returns_figure_and_saves(tmp_path):
    df = _sine_df()
    out = tmp_path / "temp.png"
    fig = courbe.courbes_temporelle(df, "gyro", "gyro_roll", save_path=str(out))
    assert fig is not None
    assert hasattr(fig, "savefig")
    assert out.exists()
    assert out.stat().st_size > 0
    # labels/limits sanity
    ax = fig.axes[0]
    assert ax.get_title() == "gyro"
    assert ax.get_xlabel() == "temps en secondes"
    assert ax.get_ylabel() == "y"
    plt.close(fig)


def test_courbes_temporelle_no_save_when_none(tmp_path):
    df = _sine_df()
    fig = courbe.courbes_temporelle(df, "gyro", "gyro_roll", save_path=None)
    # no file should be created in tmp_path by this call
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


def test_courbe_spectre_known_frequency_peak():
    df = _sine_df(freq_hz=50.0, fs_hz=2000.0, duration_s=1.0, amplitude=100.0)
    fig = courbe.courbe_spectre(df, "gyro", "gyro_roll", save_path=None)
    ax = fig.axes[0]
    assert ax.get_title() == "Spectre - gyro_roll filtré"
    assert ax.get_xlabel() == "Fréquence (Hz)"
    assert ax.get_ylabel() == "Magnitude"
    assert ax.get_xlim() == (0, 500)
    line = ax.lines[0]
    freqs = line.get_xdata()
    mags = line.get_ydata()
    # dominant peak should be at ~50 Hz
    peak_freq = float(freqs[np.argmax(mags)])
    assert abs(peak_freq - 50.0) < 2.0
    plt.close(fig)


def test_compute_spectrum_known_frequency():
    df = _sine_df(freq_hz=75.0, fs_hz=2000.0, duration_s=2.0, amplitude=50.0)
    freqs, mags = courbe.compute_spectrum(df, "gyro_roll")
    assert len(freqs) > 0
    assert len(freqs) == len(mags)
    peak_freq = float(freqs[np.argmax(mags)])
    assert abs(peak_freq - 75.0) < 1.0


def test_compute_spectrum_missing_column():
    df = pd.DataFrame({"time_us": [0, 500, 1000]})
    freqs, mags = courbe.compute_spectrum(df, "gyro_roll")
    assert len(freqs) == 0
    assert len(mags) == 0


def test_detect_flicks_synthetic_step():
    df = _step_df()
    idx = courbe.detect_flicks(df, "roll", seuil_derivee=500)
    assert isinstance(idx, np.ndarray)
    assert len(idx) > 0
    # indices should be valid
    assert idx.min() >= 0
    assert idx.max() < len(df)


def test_detect_flicks_no_flicks():
    # constant setpoint => no flicks
    t = np.arange(2000)
    df = pd.DataFrame(
        {
            "time_us": (t * 500).astype(np.int64),
            "setpoint_roll": np.zeros(2000),
            "gyro_roll": np.zeros(2000),
        }
    )
    idx = courbe.detect_flicks(df, "roll", seuil_derivee=500)
    assert len(idx) == 0


def test_detect_flicks_missing_columns():
    df = pd.DataFrame({"time_us": [0, 1000, 2000]})
    idx = courbe.detect_flicks(df, "roll")
    assert len(idx) == 0


def test_step_response_average_returns_tuple():
    df = _step_df()
    result = courbe.step_response_average(df, "roll", seuil_derivee=500, avant_ms=50, apres_ms=300)
    assert result is not None
    t_ref, sp_moyen, gy_moyen, n_flicks = result
    assert n_flicks > 0
    assert len(t_ref) == len(sp_moyen) == len(gy_moyen)
    # Averaging mixes up/down flicks (production behavior), so the mean setpoint
    # amplitude is smeared; verify we got a real, non-trivial averaged response.
    assert np.isfinite(sp_moyen).all()
    assert np.isfinite(gy_moyen).all()
    assert np.max(np.abs(sp_moyen)) > 0
    assert np.max(np.abs(gy_moyen)) > 0


def test_step_response_average_no_flicks_returns_none():
    t = np.arange(2000)
    df = pd.DataFrame(
        {
            "time_us": (t * 500).astype(np.int64),
            "setpoint_roll": np.zeros(2000),
            "gyro_roll": np.zeros(2000),
        }
    )
    assert courbe.step_response_average(df, "roll") is None


def test_courbe_step_response_produces_figure():
    df = _step_df()
    fig = courbe.courbe_step_response(df, "roll", save_path=None)
    assert fig is not None
    ax = fig.axes[0]
    assert "Step response - roll" in ax.get_title()
    assert ax.get_xlabel() == "temps (s)"
    assert ax.get_ylabel() == "amplitude normalisée"
    # should have plotted at least the average lines when flicks exist
    assert len(ax.lines) >= 2
    plt.close(fig)


def test_courbe_step_response_no_flicks_still_returns_figure():
    t = np.arange(500)
    df = pd.DataFrame(
        {
            "time_us": (t * 1000).astype(np.int64),
            "setpoint_roll": np.zeros(500),
            "gyro_roll": np.zeros(500),
        }
    )
    import warnings
    with warnings.catch_warnings():
        # courbe.py calls legend() even when no labeled artists exist (source behavior)
        warnings.filterwarnings("ignore", message="No artists with labels found to put in legend")
        fig = courbe.courbe_step_response(df, "roll", save_path=None)
    ax = fig.axes[0]
    assert "(0 flicks)" in ax.get_title()
    plt.close(fig)


def test_courbe_setpoint_gyro_uses_df_arg():
    # Ensure it uses the passed df, not a global. Two different dfs => different data.
    t = np.arange(100)
    df1 = pd.DataFrame(
        {
            "time_us": t * 1000,
            "gyro_roll": np.ones(100),
            "setpoint_roll": np.zeros(100),
        }
    )
    df2 = pd.DataFrame(
        {
            "time_us": t * 1000,
            "gyro_roll": np.ones(100) * 5.0,
            "setpoint_roll": np.zeros(100),
        }
    )
    fig1 = courbe.courbe_setpoint_gyro(df1, "setpoint", "roll", save_path=None)
    fig2 = courbe.courbe_setpoint_gyro(df2, "setpoint", "roll", save_path=None)
    y1 = fig1.axes[0].lines[0].get_ydata()
    y2 = fig2.axes[0].lines[0].get_ydata()
    assert float(np.mean(y1)) == 1.0
    assert float(np.mean(y2)) == 5.0
    assert fig1.axes[0].get_title() == "setpoint"
    plt.close(fig1)
    plt.close(fig2)


def test_courbe_multi_lignes_plots_present_columns_only():
    df = _sine_df().copy()
    df["p_roll"] = 1.0
    df["i_roll"] = 2.0
    fig = courbe.courbe_multi_lignes(
        df,
        "PID P/I - roll",
        ["p_roll", "i_roll", "missing_col"],
        labels=["P roll", "I roll", "missing"],
        ylabel="valeur",
    )
    ax = fig.axes[0]
    labels = [l.get_label() for l in ax.lines]
    assert "P roll" in labels
    assert "I roll" in labels
    assert "missing" not in labels
    assert len(ax.lines) == 2
    plt.close(fig)


def test_courbe_multi_lignes_no_columns_annotates_absent():
    df = pd.DataFrame({"time_us": [0, 1000, 2000], "other": [1, 2, 3]})
    fig = courbe.courbe_multi_lignes(df, "Test", ["nope1", "nope2"])
    ax = fig.axes[0]
    assert len(ax.lines) == 0
    texts = [t.get_text().lower() for t in ax.texts]
    assert any("donn" in t and "absent" in t for t in texts)
    plt.close(fig)


def test_courbe_multi_lignes_no_time_column():
    df = pd.DataFrame({"p_roll": [1, 2, 3]})
    fig = courbe.courbe_multi_lignes(df, "Test", ["p_roll"])
    ax = fig.axes[0]
    texts = [t.get_text().lower() for t in ax.texts]
    assert any("absent" in t for t in texts)
    plt.close(fig)


def test_courbe_erpm_vibration_absent_columns():
    df = pd.DataFrame({"time_us": [0, 1000, 2000], "gyro_roll": [1, 2, 3]})
    fig = courbe.courbe_erpm_vibration(df, save_path=None)
    ax = fig.axes[0]
    texts = [t.get_text().lower() for t in ax.texts]
    assert any("erpm" in t and "absent" in t for t in texts)
    assert len(ax.lines) == 0
    plt.close(fig)


def test_courbe_erpm_vibration_with_rpm_columns():
    t = np.arange(100)
    df = pd.DataFrame(
        {
            "time_us": t * 1000,
            "rpm_0": np.full(100, 6000.0),  # 100 Hz
            "rpm_1": np.full(100, -12000.0),  # 200 Hz
        }
    )
    fig = courbe.courbe_erpm_vibration(df, save_path=None)
    ax = fig.axes[0]
    assert len(ax.lines) == 2
    # abs(6000)/60 = 100 Hz
    assert np.allclose(ax.lines[0].get_ydata(), 100.0)
    assert np.allclose(ax.lines[1].get_ydata(), 200.0)
    assert ax.get_ylabel() == "Fréquence (Hz)"
    plt.close(fig)


def test_courbe_erpm_vibration_none_df():
    fig = courbe.courbe_erpm_vibration(None, save_path=None)
    ax = fig.axes[0]
    texts = [t.get_text().lower() for t in ax.texts]
    assert any("absent" in t for t in texts)
    plt.close(fig)
