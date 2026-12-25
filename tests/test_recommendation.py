import recommendation


def _base_analysis(**overrides):
    a = {
        "n_samples": 1000,
        "duration_s": 10.0,
        "sample_rate_hz": 4000.0,
        "flick_counts": {"roll": 5, "pitch": 5},
        "noise_ratio": {"roll": 1.0, "pitch": 1.0, "yaw": 1.0},
        "dominant_freq_hz": {
            "gyro_roll": 50.0,
            "gyro_pitch": 50.0,
            "gyro_yaw": 50.0,
            "d_roll": 50.0,
            "d_pitch": 50.0,
        },
        "dominant_mag": {
            "gyro_roll": 1.0,
            "gyro_pitch": 1.0,
            "gyro_yaw": 1.0,
            "d_roll": 1.0,
            "d_pitch": 1.0,
        },
        "step_overshoot_pct": {"roll": 5.0, "pitch": 5.0},
        "oscillation": {
            "roll": {"band_ratio": 0.1, "peak_freq_hz": 20.0, "peak_mag": 1.0},
            "pitch": {"band_ratio": 0.1, "peak_freq_hz": 20.0, "peak_mag": 1.0},
        },
    }
    a.update(overrides)
    return a


def test_detect_flags_returns_list_of_dicts_with_required_keys():
    flags = recommendation.detect_flags(_base_analysis())
    assert isinstance(flags, list)
    # base has no problematic flags except maybe none; should be empty
    for f in flags:
        assert set(f.keys()) == {
            "flag",
            "topic",
            "severity",
            "title",
            "metric",
            "value",
            "related_plot",
        }


def test_detect_flags_short_log():
    flags = recommendation.detect_flags(_base_analysis(duration_s=None, n_samples=10, sample_rate_hz=None))
    codes = [f["flag"] for f in flags]
    assert "SHORT_LOG" in codes
    f = [x for x in flags if x["flag"] == "SHORT_LOG"][0]
    assert f["topic"] == "data"
    assert f["severity"] == "info"


def test_detect_flags_short_log_n_samples_lt_100():
    flags = recommendation.detect_flags(_base_analysis(n_samples=99))
    assert any(f["flag"] == "SHORT_LOG" for f in flags)


def test_detect_flags_no_flicks():
    flags = recommendation.detect_flags(_base_analysis(flick_counts={"roll": 0, "pitch": 0}))
    codes = [f["flag"] for f in flags]
    assert "NO_FLICKS" in codes
    f = [x for x in flags if x["flag"] == "NO_FLICKS"][0]
    assert f["related_plot"] == "step"


def test_detect_flags_overshoot_threshold():
    # boundary 20 should NOT fire (> 20)
    flags_20 = recommendation.detect_flags(_base_analysis(step_overshoot_pct={"roll": 20.0, "pitch": 0.0}))
    assert not any(f["flag"] == "OVERSHOOT_ROLL" for f in flags_20)
    flags_21 = recommendation.detect_flags(_base_analysis(step_overshoot_pct={"roll": 21.0, "pitch": 0.0}))
    assert any(f["flag"] == "OVERSHOOT_ROLL" for f in flags_21)


def test_detect_flags_oscillation_threshold():
    # boundary 0.50 excluded
    a = _base_analysis(
        oscillation={
            "roll": {"band_ratio": 0.50, "peak_freq_hz": 30.0, "peak_mag": 1.0},
            "pitch": {"band_ratio": 0.1, "peak_freq_hz": 20.0, "peak_mag": 1.0},
        }
    )
    flags = recommendation.detect_flags(a)
    assert not any(f["flag"] == "OSCILLATION_ROLL" for f in flags)
    a2 = _base_analysis(
        oscillation={
            "roll": {"band_ratio": 0.51, "peak_freq_hz": 30.0, "peak_mag": 1.0},
            "pitch": {"band_ratio": 0.1, "peak_freq_hz": 20.0, "peak_mag": 1.0},
        }
    )
    flags2 = recommendation.detect_flags(a2)
    assert any(f["flag"] == "OSCILLATION_ROLL" for f in flags2)


def test_detect_flags_gyro_filter_high_threshold():
    # boundary 3.0 excluded
    flags = recommendation.detect_flags(_base_analysis(noise_ratio={"roll": 3.0, "pitch": 1.0, "yaw": 1.0}))
    assert not any(f["flag"] == "GYRO_FILTER_HIGH_ROLL" for f in flags)
    flags2 = recommendation.detect_flags(_base_analysis(noise_ratio={"roll": 3.1, "pitch": 1.0, "yaw": 1.0}))
    assert any(f["flag"] == "GYRO_FILTER_HIGH_ROLL" for f in flags2)


def test_detect_flags_vibration_peak_threshold():
    # > 150
    flags = recommendation.detect_flags(
        _base_analysis(
            dominant_freq_hz={
                "gyro_roll": 150.0,
                "gyro_pitch": 50.0,
                "gyro_yaw": 50.0,
                "d_roll": 50.0,
                "d_pitch": 50.0,
            }
        )
    )
    assert not any(f["flag"] == "VIBRATION_PEAK_ROLL" for f in flags)
    flags2 = recommendation.detect_flags(
        _base_analysis(
            dominant_freq_hz={
                "gyro_roll": 151.0,
                "gyro_pitch": 50.0,
                "gyro_yaw": 50.0,
                "d_roll": 50.0,
                "d_pitch": 50.0,
            }
        )
    )
    assert any(f["flag"] == "VIBRATION_PEAK_ROLL" for f in flags2)


def test_detect_flags_order_deterministic():
    a = _base_analysis(
        duration_s=None,
        n_samples=10,
        sample_rate_hz=None,
        flick_counts={"roll": 0, "pitch": 0},
        step_overshoot_pct={"roll": 30.0, "pitch": 25.0},
        oscillation={
            "roll": {"band_ratio": 0.8, "peak_freq_hz": 30.0, "peak_mag": 1.0},
            "pitch": {"band_ratio": 0.7, "peak_freq_hz": 25.0, "peak_mag": 1.0},
        },
        noise_ratio={"roll": 5.0, "pitch": 4.0, "yaw": 6.0},
        dominant_freq_hz={
            "gyro_roll": 200.0,
            "gyro_pitch": 200.0,
            "gyro_yaw": 200.0,
            "d_roll": 200.0,
            "d_pitch": 200.0,
        },
    )
    flags = recommendation.detect_flags(a)
    codes = [f["flag"] for f in flags]
    # expected order per spec
    expected_prefix = [
        "SHORT_LOG",
        "NO_FLICKS",
        "OVERSHOOT_ROLL",
        "OVERSHOOT_PITCH",
        "OSCILLATION_ROLL",
        "OSCILLATION_PITCH",
        "GYRO_FILTER_HIGH_ROLL",
        "GYRO_FILTER_HIGH_PITCH",
        "GYRO_FILTER_HIGH_YAW",
    ]
    assert codes[: len(expected_prefix)] == expected_prefix
    # vibration peaks after gyro_filter_high
    assert "VIBRATION_PEAK_ROLL" in codes
    assert codes.index("GYRO_FILTER_HIGH_YAW") < codes.index("VIBRATION_PEAK_ROLL")


def test_detect_flags_skips_none_metrics():
    a = _base_analysis(
        step_overshoot_pct={"roll": None, "pitch": None},
        oscillation={"roll": None, "pitch": None},
        noise_ratio={"roll": None, "pitch": None, "yaw": None},
        dominant_freq_hz={
            "gyro_roll": None,
            "gyro_pitch": None,
            "gyro_yaw": None,
            "d_roll": None,
            "d_pitch": None,
        },
    )
    flags = recommendation.detect_flags(a)
    codes = [f["flag"] for f in flags]
    assert not any(c.startswith("OVERSHOOT_") for c in codes)
    assert not any(c.startswith("OSCILLATION_") for c in codes)
    assert not any(c.startswith("GYRO_FILTER_HIGH_") for c in codes)
    assert not any(c.startswith("VIBRATION_PEAK_") for c in codes)


def test_recommend_matches_flags_one_to_one():
    a = _base_analysis(
        flick_counts={"roll": 0, "pitch": 0},
        step_overshoot_pct={"roll": 30.0, "pitch": 5.0},
    )
    flags = recommendation.detect_flags(a)
    recs = recommendation.recommend(a)
    # last is reminder
    assert recs[-1]["flag"] is None
    assert recs[-1]["number"] is None
    flag_recs = recs[:-1]
    assert len(flag_recs) == len(flags)
    for i, (f, r) in enumerate(zip(flags, flag_recs), start=1):
        assert r["flag"] == f["flag"]
        assert r["number"] == i
        assert r["topic"] == f["topic"]
        assert r["severity"] == f["severity"]


def test_recommend_has_required_keys():
    recs = recommendation.recommend(_base_analysis(flick_counts={"roll": 0, "pitch": 0}))
    for r in recs:
        assert set(r.keys()) == {
            "number",
            "flag",
            "topic",
            "severity",
            "title",
            "message",
            "related_plot",
        }
        assert isinstance(r["message"], str)
        assert r["message"]


def test_recommend_always_ends_with_reminder():
    recs = recommendation.recommend(_base_analysis())
    assert recs[-1]["number"] is None
    assert recs[-1]["flag"] is None
    assert recs[-1]["topic"] == "data"
    assert "prudence" in recs[-1]["title"].lower() or "rappel" in recs[-1]["title"].lower()


def test_recommend_none_analysis_no_crash():
    recs = recommendation.recommend(None)
    assert isinstance(recs, list)
    assert recs[-1]["flag"] is None
