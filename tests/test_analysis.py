"""Tests des métriques documentées dans analysis.analyze (Milestone 1)."""

import numpy as np
import pytest

import analysis

from conftest import make_df, sine_df, step_df

EXPECTED_KEYS = {
    'n_samples', 'duration_s', 'sample_rate_hz', 'flick_counts',
    'noise_ratio', 'dominant_freq_hz', 'dominant_mag', 'step_overshoot_pct',
}


def test_analyze_returns_documented_structure(full_columns_df):
    res = analysis.analyze(full_columns_df)
    assert isinstance(res, dict)
    assert set(res.keys()) == EXPECTED_KEYS
    assert set(res['flick_counts'].keys()) == {'roll', 'pitch'}
    assert set(res['noise_ratio'].keys()) == {'roll', 'pitch', 'yaw'}
    assert set(res['dominant_freq_hz'].keys()) == {
        'gyro_roll', 'gyro_pitch', 'gyro_yaw', 'd_roll', 'd_pitch'}
    assert set(res['dominant_mag'].keys()) == set(res['dominant_freq_hz'].keys())
    assert set(res['step_overshoot_pct'].keys()) == {'roll', 'pitch'}
    assert isinstance(res['n_samples'], int)


def test_analyze_duration_and_sample_rate():
    t = np.arange(2000) / 1000.0  # 0 .. 1.999 s -> durée 1.999 s, fs 1000 Hz
    df = make_df(t, gyro_roll=np.zeros(2000))
    res = analysis.analyze(df)
    assert res['n_samples'] == 2000
    assert res['duration_s'] == pytest.approx(1.999, abs=1e-6)
    assert res['sample_rate_hz'] == pytest.approx(1000.0, rel=1e-6)


def test_analyze_noise_ratio_is_exact_amplitude_ratio():
    n = 1000
    t = np.arange(n) / 1000.0
    unfilt = 5.0 * np.sin(2 * np.pi * 40.0 * t)
    filt = 2.0 * np.sin(2 * np.pi * 40.0 * t)  # ratio exact = 2.5
    df = make_df(
        t,
        gyro_unfilt_roll=unfilt, gyro_roll=filt,
        gyro_unfilt_pitch=unfilt, gyro_pitch=unfilt,  # ratio = 1.0
        gyro_unfilt_yaw=unfilt, gyro_yaw=np.zeros(n),  # dénominateur nul -> None
    )
    res = analysis.analyze(df)
    assert res['noise_ratio']['roll'] == pytest.approx(2.5, rel=1e-9)
    assert res['noise_ratio']['pitch'] == pytest.approx(1.0, rel=1e-9)
    assert res['noise_ratio']['yaw'] is None


def test_analyze_dominant_frequency_from_synthetic_sine():
    df, _, _ = sine_df(freq_hz=60.0, amplitude=2.0, fs=1000.0, duration_s=2.0)
    res = analysis.analyze(df)
    assert res['dominant_freq_hz']['gyro_roll'] == pytest.approx(60.0, abs=0.5)
    assert res['dominant_mag']['gyro_roll'] == pytest.approx(1.0, rel=0.01)
    assert res['dominant_freq_hz']['gyro_pitch'] is None
    assert res['dominant_mag']['gyro_pitch'] is None


def test_analyze_step_overshoot_and_flick_counts():
    df = step_df(step_time_s=0.3, amplitude=1000.0, overshoot_factor=1.25)
    res = analysis.analyze(df)
    assert res['flick_counts']['roll'] >= 1
    assert res['flick_counts']['pitch'] == 0
    assert res['step_overshoot_pct']['roll'] == pytest.approx(25.0, abs=1e-6)
    assert res['step_overshoot_pct']['pitch'] is None


def test_analyze_no_flick_gives_none_overshoot():
    t = np.arange(500) / 1000.0
    df = make_df(t, setpoint_roll=np.zeros(500), gyro_roll=np.zeros(500),
                 setpoint_pitch=np.zeros(500), gyro_pitch=np.zeros(500))
    res = analysis.analyze(df)
    assert res['flick_counts'] == {'roll': 0, 'pitch': 0}
    assert res['step_overshoot_pct'] == {'roll': None, 'pitch': None}


def test_analyze_one_row_dataframe():
    df = make_df([0.0], gyro_roll=0.0, gyro_unfilt_roll=0.0,
                 setpoint_roll=0.0, d_roll=0.0)
    res = analysis.analyze(df)
    assert set(res.keys()) == EXPECTED_KEYS
    assert res['n_samples'] == 1
    assert res['duration_s'] is None
    assert res['sample_rate_hz'] is None
    assert res['flick_counts'] == {'roll': 0, 'pitch': 0}
    assert all(v is None for v in res['noise_ratio'].values())
    assert all(v is None for v in res['dominant_freq_hz'].values())
    assert all(v is None for v in res['dominant_mag'].values())
    assert all(v is None for v in res['step_overshoot_pct'].values())


def test_analyze_one_row_with_only_time_column():
    """Un log d'une seule ligne ne doit jamais lever d'exception."""
    res = analysis.analyze(make_df([0.0]))
    assert set(res.keys()) == EXPECTED_KEYS
    assert res['n_samples'] == 1
    assert res['duration_s'] is None
    assert res['sample_rate_hz'] is None


def test_analyze_zero_amplitude_signals():
    n = 1000
    t = np.arange(n) / 1000.0
    df = make_df(
        t,
        gyro_roll=np.zeros(n), gyro_unfilt_roll=np.zeros(n),
        gyro_pitch=np.zeros(n), gyro_unfilt_pitch=np.zeros(n),
        gyro_yaw=np.zeros(n), gyro_unfilt_yaw=np.zeros(n),
        d_roll=np.zeros(n), d_pitch=np.zeros(n),
        setpoint_roll=np.zeros(n), setpoint_pitch=np.zeros(n),
    )
    res = analysis.analyze(df)
    assert res['duration_s'] == pytest.approx(0.999, abs=1e-6)
    assert res['sample_rate_hz'] == pytest.approx(1000.0)
    assert all(v is None for v in res['noise_ratio'].values())
    assert all(v is None for v in res['dominant_freq_hz'].values())
    assert all(v is None for v in res['dominant_mag'].values())
    assert all(v is None for v in res['step_overshoot_pct'].values())


@pytest.mark.parametrize('df', [
    make_df(np.arange(1000) / 1000.0),       # uniquement time_us
    make_df(np.arange(1000) / 1000.0, unknown_col=np.ones(1000)),
    None,
])
def test_analyze_missing_columns_or_none(df):
    res = analysis.analyze(df)
    assert set(res.keys()) == EXPECTED_KEYS
    assert res['n_samples'] == (0 if df is None else 1000)
    assert res['flick_counts'] == {'roll': 0, 'pitch': 0}
    assert all(v is None for v in res['noise_ratio'].values())
    assert all(v is None for v in res['dominant_freq_hz'].values())
    assert all(v is None for v in res['dominant_mag'].values())
    assert all(v is None for v in res['step_overshoot_pct'].values())


def test_analyze_empty_dataframe():
    import pandas as pd
    res = analysis.analyze(pd.DataFrame())
    assert res['n_samples'] == 0
    assert res['duration_s'] is None
    assert res['sample_rate_hz'] is None
