"""Calcul d'indicateurs objectifs à partir d'un DataFrame de log Betaflight (V1)."""

import numpy as np
import pandas as pd

from courbe import compute_spectrum, detect_flicks, step_response_average

AXES = ('roll', 'pitch', 'yaw')
STEP_AXES = ('roll', 'pitch')
SPECTRUM_COLS = ('gyro_roll', 'gyro_pitch', 'gyro_yaw', 'd_roll', 'd_pitch')


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values ** 2)))


def analyze(df: pd.DataFrame) -> dict:
    """Compute V1 metrics for UI display and recommendation rules.

    Returns a flat dict with:
      n_samples: int
      duration_s: float | None          # (max(time_us) - min(time_us)) / 1e6
      sample_rate_hz: float | None      # 1 / median(diff(time_us) * 1e-6)
      flick_counts: dict[str, int]      # keys 'roll', 'pitch'
      noise_ratio: dict[str, float | None]        # keys 'roll', 'pitch', 'yaw'
      dominant_freq_hz: dict[str, float | None]   # keys 'gyro_roll','gyro_pitch',
                                                  # 'gyro_yaw','d_roll','d_pitch'
      dominant_mag: dict[str, float | None]       # same keys
      step_overshoot_pct: dict[str, float | None] # keys 'roll', 'pitch'
    """
    result = {
        'n_samples': 0 if df is None else int(len(df)),
        'duration_s': None,
        'sample_rate_hz': None,
        'flick_counts': {axe: 0 for axe in STEP_AXES},
        'noise_ratio': {axe: None for axe in AXES},
        'dominant_freq_hz': {col: None for col in SPECTRUM_COLS},
        'dominant_mag': {col: None for col in SPECTRUM_COLS},
        'step_overshoot_pct': {axe: None for axe in STEP_AXES},
    }
    if df is None or len(df) == 0 or 'time_us' not in df.columns:
        return result

    times = pd.to_numeric(df['time_us'], errors='coerce').to_numpy(dtype=float)
    finite_times = times[np.isfinite(times)]
    if len(finite_times) >= 2:
        result['duration_s'] = float((np.max(finite_times) - np.min(finite_times)) / 1e6)
        diffs = np.diff(times)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if len(diffs) > 0:
            dt = float(np.median(diffs) * 1e-6)
            if dt > 0:
                result['sample_rate_hz'] = float(1.0 / dt)

    for axe in STEP_AXES:
        result['flick_counts'][axe] = int(len(detect_flicks(df, axe)))

    for axe in AXES:
        col_unfilt = f'gyro_unfilt_{axe}'
        col_filt = f'gyro_{axe}'
        if col_unfilt not in df.columns or col_filt not in df.columns:
            continue
        unfilt = pd.to_numeric(df[col_unfilt], errors='coerce').to_numpy(dtype=float)
        filt = pd.to_numeric(df[col_filt], errors='coerce').to_numpy(dtype=float)
        mask = np.isfinite(unfilt) & np.isfinite(filt)
        unfilt, filt = unfilt[mask], filt[mask]
        if len(filt) == 0:
            continue
        denom = _rms(filt)
        if denom > 0:
            result['noise_ratio'][axe] = _rms(unfilt) / denom

    for col in SPECTRUM_COLS:
        if col not in df.columns:
            continue
        freqs, magnitude = compute_spectrum(df, col)
        if len(freqs) == 0 or len(magnitude) == 0:
            continue
        mask = np.isfinite(magnitude) & (freqs >= 0) & (freqs <= 500)
        if not np.any(mask):
            continue
        freqs_valid = freqs[mask]
        mag_valid = magnitude[mask]
        idx = int(np.argmax(mag_valid))
        if mag_valid[idx] <= 0:
            continue
        result['dominant_freq_hz'][col] = float(freqs_valid[idx])
        result['dominant_mag'][col] = float(mag_valid[idx])

    for axe in STEP_AXES:
        if (f'setpoint_{axe}' not in df.columns
                or f'gyro_{axe}' not in df.columns):
            continue
        averaged = step_response_average(df, axe)
        if averaged is None:
            continue
        _, _, gy_moyen, _ = averaged
        if len(gy_moyen) == 0 or not np.all(np.isfinite(gy_moyen)):
            continue
        result['step_overshoot_pct'][axe] = float(
            max(0.0, (np.max(gy_moyen) - 1.0) * 100)
        )

    return result
