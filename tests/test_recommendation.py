"""Tests des règles déterministes de recommendation.recommend (Milestone 2)."""

import copy

import pytest

from recommendation import recommend

KEYS = {'topic', 'severity', 'title', 'message', 'related_plot'}
TOPICS = {'filter', 'pid', 'data'}
SEVERITIES = {'info', 'warn'}
PLOTS = {'gyro', 'spectra', 'dterm', 'step', 'setpoint', None}
REMINDER = 'changer un seul réglage à la fois'


def clean_analysis():
    """Analyse saine et complète : aucune règle d'alerte ne doit se déclencher."""
    return {
        'n_samples': 5000,
        'duration_s': 10.0,
        'sample_rate_hz': 500.0,
        'flick_counts': {'roll': 3, 'pitch': 2},
        'noise_ratio': {'roll': 1.0, 'pitch': 1.2, 'yaw': 1.1},
        'dominant_freq_hz': {
            'gyro_roll': 60.0, 'gyro_pitch': 65.0, 'gyro_yaw': 70.0,
            'd_roll': 80.0, 'd_pitch': 85.0,
        },
        'dominant_mag': {
            'gyro_roll': 1.0, 'gyro_pitch': 1.0, 'gyro_yaw': 1.0,
            'd_roll': 0.5, 'd_pitch': 0.5,
        },
        'step_overshoot_pct': {'roll': 5.0, 'pitch': 10.0},
    }


def assert_valid_items(items):
    assert isinstance(items, list)
    for item in items:
        assert isinstance(item, dict)
        assert set(item.keys()) == KEYS
        assert item['topic'] in TOPICS
        assert item['severity'] in SEVERITIES
        assert item['related_plot'] in PLOTS
        assert isinstance(item['title'], str) and item['title']
        assert isinstance(item['message'], str) and item['message']


def test_recommend_deterministic_and_schema():
    analysis = clean_analysis()
    first = recommend(analysis)
    second = recommend(copy.deepcopy(analysis))
    assert first == second
    assert_valid_items(first)
    assert REMINDER in first[-1]['message']
    assert first[-1]['topic'] == 'data'
    assert first[-1]['severity'] == 'info'
    assert len(first) == 1  # aucune alerte sur une analyse saine


def test_recommend_skips_none_metrics():
    items = recommend({
        'n_samples': None, 'duration_s': None, 'sample_rate_hz': None,
        'flick_counts': {'roll': None, 'pitch': None},
        'noise_ratio': {'roll': None, 'pitch': None, 'yaw': None},
        'dominant_freq_hz': {k: None for k in (
            'gyro_roll', 'gyro_pitch', 'gyro_yaw', 'd_roll', 'd_pitch')},
        'step_overshoot_pct': {'roll': None, 'pitch': None},
    })
    assert_valid_items(items)
    assert [i['severity'] for i in items] == ['info', 'info', 'info']
    assert 'Log trop court' in items[0]['message']
    assert 'Aucun flick détecté' in items[1]['message']
    assert REMINDER in items[-1]['message']


def test_recommend_short_log_rules():
    for override in [
        {'duration_s': None},
        {'n_samples': 99},
        {'sample_rate_hz': None},
    ]:
        analysis = clean_analysis()
        analysis.update(override)
        items = recommend(analysis)
        assert_valid_items(items)
        assert any('Log trop court' in i['message'] for i in items)

    # n_samples == 100 et métriques présentes : pas d'alerte "trop court"
    analysis = clean_analysis()
    analysis['n_samples'] = 100
    assert not any('Log trop court' in i['message'] for i in recommend(analysis))


def test_recommend_no_flicks_rule():
    analysis = clean_analysis()
    analysis['flick_counts'] = {'roll': 0, 'pitch': 0}
    items = recommend(analysis)
    assert sum('Aucun flick détecté' in i['message'] for i in items) == 1
    assert_valid_items(items)


def test_recommend_noise_ratio_threshold():
    analysis = clean_analysis()
    analysis['noise_ratio'] = {'roll': 3.2, 'pitch': 3.0, 'yaw': 4.5}
    items = recommend(analysis)
    assert_valid_items(items)
    warns = [i for i in items if 'Filtrage gyro fort' in i['message']]
    assert len(warns) == 2  # roll puis yaw (3.0 exactement ne déclenche pas)
    assert [i['topic'] for i in warns] == ['filter', 'filter']
    assert all(i['severity'] == 'warn' and i['related_plot'] == 'gyro' for i in warns)
    assert 'roll' in warns[0]['message'] and 'yaw' in warns[1]['message']


def test_recommend_dominant_freq_threshold():
    analysis = clean_analysis()
    analysis['dominant_freq_hz']['gyro_roll'] = 180.0
    analysis['dominant_freq_hz']['d_pitch'] = 220.0
    analysis['dominant_freq_hz']['gyro_pitch'] = 150.0  # seuil exact : pas de règle
    items = recommend(analysis)
    assert_valid_items(items)
    warns = [i for i in items if 'Pic vibratoire' in i['message']]
    assert len(warns) == 2
    assert all(i['topic'] == 'filter' and i['severity'] == 'warn' for i in warns)
    assert {i['related_plot'] for i in warns} == {'spectra', 'dterm'}
    assert any('180.0 Hz' in i['message'] for i in warns)
    assert any('220.0 Hz' in i['message'] for i in warns)


def test_recommend_step_overshoot_threshold():
    analysis = clean_analysis()
    analysis['step_overshoot_pct'] = {'roll': 20.0, 'pitch': 25.4}
    items = recommend(analysis)
    assert_valid_items(items)
    warns = [i for i in items if 'Overshoot' in i['message']]
    assert len(warns) == 1
    assert warns[0]['topic'] == 'pid'
    assert warns[0]['severity'] == 'warn'
    assert warns[0]['related_plot'] == 'step'
    assert 'pitch' in warns[0]['message'] and '25.4%' in warns[0]['message']


def test_recommend_always_ends_with_reminder():
    analysis = clean_analysis()
    analysis.update({
        'n_samples': 10,
        'flick_counts': {'roll': 0, 'pitch': 0},
        'noise_ratio': {'roll': 9.0, 'pitch': 1.0, 'yaw': 1.0},
        'dominant_freq_hz': {
            'gyro_roll': 300.0, 'gyro_pitch': 30.0, 'gyro_yaw': 30.0,
            'd_roll': 30.0, 'd_pitch': 30.0,
        },
        'step_overshoot_pct': {'roll': 50.0, 'pitch': 40.0},
    })
    items = recommend(analysis)
    assert_valid_items(items)
    assert REMINDER in items[-1]['message']
    assert 'Rappel' in items[-1]['title']
    assert len(items) == 7  # court + flick + ratio + pic + 2 overshoots + rappel
