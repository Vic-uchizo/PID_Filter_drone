import numpy as np
import pandas as pd

import analysis


def _sine_df(freq_hz=50.0, fs_hz=2000.0, duration_s=1.0, amplitude=100.0, col="gyro_roll"):
    n = int(fs_hz * duration_s)
    t = np.arange(n) / fs_hz
    signal = amplitude * np.sin(2 * np.pi * freq_hz * t)
    df = pd.DataFrame({"time_us": (t * 1e6).astype(np.int64)})
    df[col] = signal
    return df


def _step_df():
    fs = 2000.0
    dt = 1.0 / fs
    segments = []
    for amp in (200, -200, 300, -250, 200):
        segments.append(np.ones(int(0.15 * fs)) * 0.0)
        segments.append(np.linspace(0, amp, int(0.01 * fs)))
        segments.append(np.ones(int(0.25 * fs)) * amp)
        segments.append(np.linspace(amp, 0, int(0.01 * fs)))
        segments.append(np.ones(int(0.1 * fs)) * 0.0)
    sp = np.concatenate(segments)
    n = len(sp)
    t = np.arange(n) * dt
    gyro = np.zeros_like(sp)
    alpha = 0.15
    for i in range(1, n):
        gyro[i] = gyro[i - 1] + alpha * (sp[i - 1] - gyro[i - 1])
    gyro = gyro * 1.1
    return pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "setpoint_roll": sp,
            "gyro_roll": gyro,
            "setpoint_pitch": sp * 0.9,
            "gyro_pitch": gyro * 0.9,
            "gyro_unfilt_roll": sp + np.random.default_rng(0).normal(0, 5, n),
            "gyro_unfilt_pitch": sp * 0.9,
            "gyro_unfilt_yaw": np.zeros(n),
            "gyro_yaw": np.zeros(n),
        }
    )


def test_analyze_returns_all_documented_keys():
    df = _sine_df()
    result = analysis.analyze(df)
    expected_keys = {
        "n_samples",
        "duration_s",
        "sample_rate_hz",
        "flick_counts",
        "noise_ratio",
        "dominant_freq_hz",
        "dominant_mag",
        "step_overshoot_pct",
        "oscillation",
    }
    assert expected_keys.issubset(result.keys())
    assert set(result["flick_counts"].keys()) == {"roll", "pitch"}
    assert set(result["noise_ratio"].keys()) == {"roll", "pitch", "yaw"}
    assert set(result["dominant_freq_hz"].keys()) == {
        "gyro_roll",
        "gyro_pitch",
        "gyro_yaw",
        "d_roll",
        "d_pitch",
    }
    assert set(result["dominant_mag"].keys()) == {
        "gyro_roll",
        "gyro_pitch",
        "gyro_yaw",
        "d_roll",
        "d_pitch",
    }
    assert set(result["step_overshoot_pct"].keys()) == {"roll", "pitch"}
    assert set(result["oscillation"].keys()) == {"roll", "pitch"}


def test_analyze_missing_columns_no_raise():
    df = pd.DataFrame({"time_us": [0, 1000, 2000, 3000], "foo": [1, 2, 3, 4]})
    result = analysis.analyze(df)
    assert result["n_samples"] == 4
    assert result["dominant_freq_hz"]["gyro_roll"] is None
    assert result["step_overshoot_pct"]["roll"] is None


def test_analyze_short_log_one_row():
    df = pd.DataFrame(
        {
            "time_us": [1000],
            "gyro_roll": [1.0],
            "gyro_unfilt_roll": [2.0],
            "setpoint_roll": [0.0],
        }
    )
    result = analysis.analyze(df)
    assert result["n_samples"] == 1
    assert result["duration_s"] is None
    assert result["sample_rate_hz"] is None
    assert result["dominant_freq_hz"]["gyro_roll"] is None
    assert result["dominant_mag"]["gyro_roll"] is None
    assert result["step_overshoot_pct"]["roll"] is None
    assert result["oscillation"]["roll"] is None
    assert result["flick_counts"]["roll"] == 0
    # noise ratio follows formula when both present and denom non-zero
    assert result["noise_ratio"]["roll"] == 2.0


def test_analyze_zero_amplitude_noise_ratio_none():
    df = pd.DataFrame(
        {
            "time_us": np.arange(100) * 1000,
            "gyro_roll": np.zeros(100),
            "gyro_unfilt_roll": np.zeros(100),
            "gyro_pitch": np.zeros(100),
            "gyro_unfilt_pitch": np.ones(100),
        }
    )
    result = analysis.analyze(df)
    # denom is 0 for roll => None
    assert result["noise_ratio"]["roll"] is None
    # pitch denom 0? gyro_pitch is zeros => denom 0 => None
    assert result["noise_ratio"]["pitch"] is None


def test_analyze_noise_ratio_exact():
    # unfilt has 2x amplitude of filt => ratio should be 2.0
    t = np.arange(2000)
    sig = np.sin(2 * np.pi * 20 * t / 2000)
    df = pd.DataFrame(
        {
            "time_us": t * 500,
            "gyro_roll": sig,
            "gyro_unfilt_roll": sig * 2.0,
            "gyro_pitch": sig,
            "gyro_unfilt_pitch": sig,
            "gyro_yaw": sig,
            "gyro_unfilt_yaw": sig,
        }
    )
    result = analysis.analyze(df)
    assert abs(result["noise_ratio"]["roll"] - 2.0) < 1e-6
    assert abs(result["noise_ratio"]["pitch"] - 1.0) < 1e-6


def test_analyze_dominant_freq_and_mag():
    df = _sine_df(freq_hz=60.0, fs_hz=2000.0, duration_s=2.0, amplitude=100.0, col="gyro_roll")
    result = analysis.analyze(df)
    assert result["dominant_freq_hz"]["gyro_roll"] is not None
    assert abs(result["dominant_freq_hz"]["gyro_roll"] - 60.0) < 1.0
    assert result["dominant_mag"]["gyro_roll"] is not None
    assert result["dominant_mag"]["gyro_roll"] > 0


def test_analyze_step_overshoot_none_when_no_flicks():
    t = np.arange(2000)
    df = pd.DataFrame(
        {
            "time_us": t * 500,
            "setpoint_roll": np.zeros(2000),
            "gyro_roll": np.zeros(2000),
            "setpoint_pitch": np.zeros(2000),
            "gyro_pitch": np.zeros(2000),
        }
    )
    result = analysis.analyze(df)
    assert result["step_overshoot_pct"]["roll"] is None
    assert result["step_overshoot_pct"]["pitch"] is None


def test_analyze_step_overshoot_non_negative_when_flicks():
    df = _step_df()
    result = analysis.analyze(df)
    # may be None if step_response_average returns None, but with this signal should detect
    # at least should not be negative
    for axe in ("roll", "pitch"):
        val = result["step_overshoot_pct"][axe]
        if val is not None:
            assert val >= 0.0


def test_analyze_oscillation_band_ratio_high_for_20hz():
    # 20 Hz pure sine on gyro_roll => energy in 5-80 band should dominate
    n = 4000
    t = np.arange(n) / 2000.0
    sig = np.sin(2 * np.pi * 20.0 * t)
    df = pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "gyro_roll": sig,
            "gyro_pitch": sig * 0.1,
        }
    )
    result = analysis.analyze(df)
    osc = result["oscillation"]["roll"]
    assert osc is not None
    assert osc["band_ratio"] is not None
    assert osc["band_ratio"] > 0.9
    assert abs(osc["peak_freq_hz"] - 20.0) < 2.0


def test_analyze_oscillation_band_ratio_low_for_200hz():
    # 200 Hz pure sine => outside 5-80 band
    n = 4000
    t = np.arange(n) / 2000.0
    sig = np.sin(2 * np.pi * 200.0 * t)
    df = pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "gyro_roll": sig,
            "gyro_pitch": sig,
        }
    )
    result = analysis.analyze(df)
    osc = result["oscillation"]["roll"]
    assert osc is not None
    assert osc["band_ratio"] is not None
    assert osc["band_ratio"] < 0.1


def test_analyze_oscillation_none_for_zero_amplitude():
    df = pd.DataFrame(
        {
            "time_us": np.arange(1000) * 500,
            "gyro_roll": np.zeros(1000),
            "gyro_pitch": np.zeros(1000),
        }
    )
    result = analysis.analyze(df)
    assert result["oscillation"]["roll"] is None
    assert result["oscillation"]["pitch"] is None


def test_analyze_oscillation_none_for_missing_column():
    df = pd.DataFrame({"time_us": np.arange(100) * 1000})
    result = analysis.analyze(df)
    assert result["oscillation"]["roll"] is None


def test_analyze_empty_df():
    result = analysis.analyze(pd.DataFrame())
    assert result["n_samples"] == 0
    assert result["duration_s"] is None


def test_analyze_none_df():
    result = analysis.analyze(None)
    assert result["n_samples"] == 0
    assert result["duration_s"] is None


# --- selection_stats (criterion 11) ---

def test_selection_stats_basic():
    t = np.arange(100) / 100.0  # 0..0.99s
    df = pd.DataFrame(
        {
            "time_us": (t * 1e6).astype(np.int64),
            "gyro_roll": np.arange(100, dtype=float),
            "setpoint_roll": np.arange(100, dtype=float) * 0.5,
            "gyro_pitch": np.ones(100) * 10.0,
            "setpoint_pitch": np.ones(100) * 9.0,
            "motor_0": np.full(100, 1500.0),
        }
    )
    stats = analysis.selection_stats(df, 0.2, 0.5)
    assert stats["t_min_s"] == 0.2
    assert stats["t_max_s"] == 0.5
    assert stats["duration_s"] == abs(0.5 - 0.2)
    assert stats["n_samples"] > 0
    # roll window should include indices 20..50
    assert "roll" in stats["per_axis"]
    roll = stats["per_axis"]["roll"]
    assert roll["gyro_min"] is not None
    assert roll["gyro_max"] is not None
    assert roll["gyro_mean"] is not None
    assert roll["gyro_rms"] is not None
    assert roll["gyro_ptp"] is not None
    assert roll["tracking_mae"] is not None
    # tracking MAE for roll: mean(|x - 0.5*x|) = mean(0.5*x)
    assert roll["tracking_mae"] > 0
    assert "motor_0" in stats["motors"]
    assert stats["motors"]["motor_0"]["mean"] == 1500.0


def test_selection_stats_reversed_bounds():
    t = np.arange(100) / 100.0
    df = pd.DataFrame({"time_us": (t * 1e6).astype(np.int64), "gyro_roll": t})
    stats = analysis.selection_stats(df, 0.5, 0.2)
    assert stats["t_min_s"] == 0.2
    assert stats["t_max_s"] == 0.5
    assert stats["n_samples"] > 0


def test_selection_stats_empty_window():
    t = np.arange(100) / 100.0
    df = pd.DataFrame({"time_us": (t * 1e6).astype(np.int64), "gyro_roll": t})
    stats = analysis.selection_stats(df, 10.0, 20.0)
    assert stats["n_samples"] == 0
    assert stats["duration_s"] == 10.0
    assert stats["per_axis"] == {}
    assert stats["motors"] == {}


def test_selection_stats_invalid_window_no_raise():
    df = pd.DataFrame({"time_us": [0, 1000, 2000], "gyro_roll": [1, 2, 3]})
    for bad in [("a", "b"), (None, 1), (float("nan"), 1), (float("inf"), 1)]:
        stats = analysis.selection_stats(df, bad[0], bad[1])
        assert isinstance(stats, dict)
        assert stats["n_samples"] == 0


def test_selection_stats_missing_columns_no_raise():
    df = pd.DataFrame({"time_us": [0, 1000, 2000, 3000], "foo": [1, 2, 3, 4]})
    stats = analysis.selection_stats(df, 0.0, 1.0)
    assert stats["n_samples"] > 0
    assert stats["per_axis"] == {}
    assert stats["motors"] == {}


def test_selection_stats_none_df():
    stats = analysis.selection_stats(None, 0.0, 1.0)
    assert stats["n_samples"] == 0
    assert stats["t_min_s"] is None


def test_selection_stats_no_time_column():
    df = pd.DataFrame({"gyro_roll": [1, 2, 3]})
    stats = analysis.selection_stats(df, 0.0, 1.0)
    assert stats["n_samples"] == 0
