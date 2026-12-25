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
      oscillation: dict[str, dict | None]         # keys 'roll', 'pitch';
                                                  # {'band_ratio': float | None,
                                                  #  'peak_freq_hz': float | None,
                                                  #  'peak_mag': float | None}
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
        'oscillation': {axe: None for axe in STEP_AXES},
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

    for axe in STEP_AXES:
        freqs, magnitude = compute_spectrum(df, f'gyro_{axe}')
        if len(freqs) == 0 or len(magnitude) == 0:
            continue
        valid = np.isfinite(magnitude) & (freqs >= 0) & (freqs <= 500)
        mag2 = magnitude ** 2
        total = float(np.sum(mag2[valid]))
        if not np.isfinite(total) or total <= 0:
            continue
        band = valid & (freqs >= 5) & (freqs <= 80)
        if not np.any(band):
            continue
        band_mag = magnitude[band]
        idx = int(np.argmax(band_mag))
        result['oscillation'][axe] = {
            'band_ratio': float(np.sum(mag2[band]) / total),
            'peak_freq_hz': float(freqs[band][idx]),
            'peak_mag': float(band_mag[idx]),
        }

    return result


def selection_stats(df: pd.DataFrame, t_min_s: float, t_max_s: float) -> dict:
    """Stats for a user-selected time window [t_min_s, t_max_s] (seconds, time_us/1e6).

    Returns:
      t_min_s, t_max_s, duration_s, n_samples,
      per_axis: {axis: {gyro_min, gyro_max, gyro_mean, gyro_rms, gyro_ptp,
                        setpoint_min, setpoint_max, setpoint_mean,
                        tracking_mae}}  # axes roll/pitch/yaw when columns exist
      motors: {col: {min,max,mean}} for motor_0..3 present
    Missing columns/empty window -> None values / missing keys, never raises.
    """
    result = {
        't_min_s': None,
        't_max_s': None,
        'duration_s': None,
        'n_samples': 0,
        'per_axis': {},
        'motors': {},
    }
    if df is None or not isinstance(df, pd.DataFrame) or 'time_us' not in df.columns:
        return result
    try:
        t_min = float(t_min_s)
        t_max = float(t_max_s)
    except (TypeError, ValueError):
        return result
    if not np.isfinite(t_min) or not np.isfinite(t_max):
        return result
    if t_min > t_max:
        t_min, t_max = t_max, t_min
    result['t_min_s'] = t_min
    result['t_max_s'] = t_max
    result['duration_s'] = float(t_max - t_min)

    times = pd.to_numeric(df['time_us'], errors='coerce').to_numpy(dtype=float) / 1e6
    mask = np.isfinite(times) & (times >= t_min) & (times <= t_max)
    result['n_samples'] = int(np.count_nonzero(mask))
    if not np.any(mask):
        return result

    def _stats(arr):
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return {'min': None, 'max': None, 'mean': None}
        return {
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'mean': float(np.mean(arr)),
        }

    for axe in ('roll', 'pitch', 'yaw'):
        gyro_col = f'gyro_{axe}'
        sp_col = f'setpoint_{axe}'
        if gyro_col not in df.columns and sp_col not in df.columns:
            continue
        axis_data = {
            'gyro_min': None, 'gyro_max': None, 'gyro_mean': None,
            'gyro_rms': None, 'gyro_ptp': None,
            'setpoint_min': None, 'setpoint_max': None, 'setpoint_mean': None,
            'tracking_mae': None,
        }
        gyro = None
        sp = None
        if gyro_col in df.columns:
            gyro = pd.to_numeric(df.loc[mask, gyro_col], errors='coerce').to_numpy(dtype=float)
            gyro_f = gyro[np.isfinite(gyro)]
            if len(gyro_f) > 0:
                axis_data['gyro_min'] = float(np.min(gyro_f))
                axis_data['gyro_max'] = float(np.max(gyro_f))
                axis_data['gyro_mean'] = float(np.mean(gyro_f))
                axis_data['gyro_rms'] = float(np.sqrt(np.mean(gyro_f ** 2)))
                axis_data['gyro_ptp'] = float(np.max(gyro_f) - np.min(gyro_f))
        if sp_col in df.columns:
            sp = pd.to_numeric(df.loc[mask, sp_col], errors='coerce').to_numpy(dtype=float)
            sp_f = sp[np.isfinite(sp)]
            if len(sp_f) > 0:
                axis_data['setpoint_min'] = float(np.min(sp_f))
                axis_data['setpoint_max'] = float(np.max(sp_f))
                axis_data['setpoint_mean'] = float(np.mean(sp_f))
        if gyro is not None and sp is not None:
            valid = np.isfinite(gyro) & np.isfinite(sp)
            if np.any(valid):
                axis_data['tracking_mae'] = float(np.mean(np.abs(gyro[valid] - sp[valid])))
        result['per_axis'][axe] = axis_data

    for col in ('motor_0', 'motor_1', 'motor_2', 'motor_3'):
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df.loc[mask, col], errors='coerce').to_numpy(dtype=float)
        result['motors'][col] = _stats(vals)

    return result
