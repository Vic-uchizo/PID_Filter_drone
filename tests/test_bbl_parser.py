"""Tests de non-régression de bbl_parser.py (doit rester inchangé)."""

import os

import pandas as pd
import pytest

from bbl_parser import COLUMN, mise_en_dataframe

from conftest import ROOT

SAMPLE_DIR = os.path.join(ROOT, 'fichier test')
SAMPLES = [
    os.path.join(SAMPLE_DIR, 'btfl_all_2.bbl'),
    os.path.join(SAMPLE_DIR, 'Blackbox Log Example Oscar 4S 5inch Freestyle.BBL'),
]


def test_column_mapping_exposes_documented_aliases():
    expected = {
        'time': 'time_us',
        'gyroADC[0]': 'gyro_roll',
        'gyroADC[1]': 'gyro_pitch',
        'gyroADC[2]': 'gyro_yaw',
        'gyroUnfilt[0]': 'gyro_unfilt_roll',
        'gyroUnfilt[1]': 'gyro_unfilt_pitch',
        'gyroUnfilt[2]': 'gyro_unfilt_yaw',
        'setpoint[0]': 'setpoint_roll',
        'setpoint[1]': 'setpoint_pitch',
        'setpoint[2]': 'setpoint_yaw',
        'axisD[0]': 'd_roll',
        'axisD[1]': 'd_pitch',
    }
    for key, value in expected.items():
        assert COLUMN[key] == value


@pytest.mark.parametrize('path', SAMPLES, ids=lambda p: os.path.basename(p))
def test_mise_en_dataframe_on_real_sample(path):
    """Smoke test : les fichiers .bbl d'exemple sont toujours lisibles."""
    assert os.path.isfile(path), f'Fichier d\'exemple manquant : {path}'
    df = mise_en_dataframe(path, COLUMN)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert 'time_us' in df.columns
    assert 'gyro_roll' in df.columns
    assert df['time_us'].is_monotonic_increasing or len(df) == 1
