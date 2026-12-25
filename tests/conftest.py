"""Configuration commune des tests (backend Agg, données synthétiques)."""

import os
import sys

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _close_figures():
    """Ferme les figures créées par chaque test pour éviter les fuites mémoire."""
    yield
    plt.close('all')


def make_df(times_s, **columns):
    """Construit un DataFrame de log synthétique à partir de temps en secondes."""
    data = {'time_us': np.asarray(times_s, dtype=float) * 1e6}
    for name, values in columns.items():
        data[name] = np.asarray(values, dtype=float)
    return pd.DataFrame(data)


def sine_df(freq_hz=60.0, amplitude=2.0, duration_s=2.0, fs=1000.0, dc=0.0):
    """Signal sinusoïdal de fréquence connue (amplitude crête `amplitude`)."""
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    signal = dc + amplitude * np.sin(2 * np.pi * freq_hz * t)
    return make_df(t, gyro_roll=signal), t, signal


def step_df(fs=1000.0, duration_s=1.0, step_time_s=0.2,
            amplitude=1000.0, overshoot_factor=1.3, axe='roll'):
    """Log synthétique contenant un flick (échelon du setpoint)."""
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    sp = np.where(t >= step_time_s, amplitude, 0.0)
    gy = np.where(t >= step_time_s, amplitude * overshoot_factor, 0.0)
    return make_df(
        t,
        **{f'setpoint_{axe}': sp, f'gyro_{axe}': gy},
    )


@pytest.fixture
def full_columns_df():
    """DataFrame synthétique contenant toutes les colonnes utilisées par l'UI."""
    fs = 1000.0
    n = 1000
    t = np.arange(n) / fs
    sp_roll = np.where(t >= 0.4, 1000.0, 0.0)
    sp_pitch = np.where(t >= 0.7, 1000.0, 0.0)
    noise = 2.0 * np.sin(2 * np.pi * 60.0 * t)
    return make_df(
        t,
        setpoint_roll=sp_roll,
        setpoint_pitch=sp_pitch,
        gyro_roll=0.6 * noise,
        gyro_unfilt_roll=noise,
        gyro_pitch=0.5 * noise,
        gyro_unfilt_pitch=noise,
        gyro_yaw=0.4 * noise,
        gyro_unfilt_yaw=noise,
        d_roll=3.0 * np.sin(2 * np.pi * 200.0 * t),
        d_pitch=2.0 * np.sin(2 * np.pi * 200.0 * t),
    )
