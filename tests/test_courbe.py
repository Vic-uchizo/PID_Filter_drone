"""Tests des helpers purs et des fonctions de tracé de courbe.py."""

import ast
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

import courbe

from conftest import ROOT, make_df, sine_df, step_df


# ---------------------------------------------------------------------------
# Critère 2 : import sans effets de bord
# ---------------------------------------------------------------------------

def test_import_has_no_side_effects(tmp_path):
    """Importer courbe.py depuis un autre cwd ne lit aucun fichier,
    ne crée aucune figure et ne force pas le backend Matplotlib."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "import matplotlib, matplotlib.pyplot as plt\n"
        "import courbe\n"
        "print(matplotlib.get_backend().lower())\n"
        "print(len(plt.get_fignums()))\n"
    )
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    proc = subprocess.run(
        [sys.executable, '-c', code],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert lines[-2] == 'agg', 'courbe.py ne doit pas imposer un backend GUI'
    assert lines[-1] == '0', 'aucune figure ne doit être créée à l\'import'
    assert plt.get_fignums() == []


def test_courbe_source_has_no_module_level_use_or_file_load():
    """Vérification statique : pas de matplotlib.use ni d'appel à
    mise_en_dataframe hors du bloc __main__."""
    path = os.path.join(ROOT, 'courbe.py')
    with open(path, encoding='utf-8') as fh:
        source = fh.read()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            continue
        code = ast.get_source_segment(source, node) or ''
        assert 'matplotlib.use' not in code
        assert 'mise_en_dataframe(' not in code


# ---------------------------------------------------------------------------
# Critère 4 : helpers purs
# ---------------------------------------------------------------------------

def test_compute_spectrum_sine_peak_at_known_frequency():
    df, t, signal = sine_df(freq_hz=60.0, amplitude=2.0, duration_s=2.0, fs=1000.0)
    freqs, mag = courbe.compute_spectrum(df, 'gyro_roll')
    assert len(freqs) == len(mag) > 0
    peak = int(np.argmax(mag))
    assert freqs[peak] == pytest.approx(60.0, abs=0.5)
    assert mag[peak] == pytest.approx(1.0, rel=0.01)  # amplitude / 2


def test_compute_spectrum_centers_dc_offset():
    df, _, _ = sine_df(freq_hz=80.0, amplitude=1.0, duration_s=1.0, fs=1000.0, dc=500.0)
    freqs, mag = courbe.compute_spectrum(df, 'gyro_roll')
    assert freqs[int(np.argmax(mag))] == pytest.approx(80.0, abs=1.0)


@pytest.mark.parametrize('df,col', [
    (make_df(np.arange(5) / 1000.0), 'gyro_roll'),
    (make_df([0.0], gyro_roll=1.0), 'gyro_roll'),
    (None, 'gyro_roll'),
])
def test_compute_spectrum_degenerate_inputs(df, col):
    freqs, mag = courbe.compute_spectrum(df, col)
    assert len(freqs) == 0 and len(mag) == 0


def test_detect_flicks_on_synthetic_step():
    df = step_df(step_time_s=0.2, fs=1000.0, duration_s=1.0)
    idx = courbe.detect_flicks(df, 'roll')
    assert len(idx) == 1
    assert abs(idx[0] - 200) <= 2


def test_detect_flicks_no_flick_and_dedup():
    t = np.arange(1000) / 1000.0
    constant = make_df(t, setpoint_roll=np.zeros(1000))
    assert len(courbe.detect_flicks(constant, 'roll')) == 0

    # Deux transitions à 20 ms : un seul flick retenu (fenêtre 100 ms)
    sp_close = np.where(t >= 0.22, 0.0, np.where(t >= 0.2, 1000.0, 0.0))
    df_close = make_df(t, setpoint_roll=sp_close)
    assert len(courbe.detect_flicks(df_close, 'roll')) == 1

    # Deux transitions à 220 ms : deux flicks distincts
    sp_far = np.where(t >= 0.42, 0.0, np.where(t >= 0.2, 1000.0, 0.0))
    df_far = make_df(t, setpoint_roll=sp_far)
    assert len(courbe.detect_flicks(df_far, 'roll')) == 2


@pytest.mark.parametrize('df', [
    make_df(np.arange(5) / 1000.0),           # colonne absente
    make_df([0.0], setpoint_roll=1.0),        # une seule ligne
    None,
])
def test_detect_flicks_degenerate_inputs(df):
    assert len(courbe.detect_flicks(df, 'roll')) == 0


def test_step_response_average_on_synthetic_step():
    df = step_df(step_time_s=0.2, fs=1000.0, duration_s=1.0, overshoot_factor=1.3)
    result = courbe.step_response_average(df, 'roll')
    assert result is not None
    t_ref, sp_moyen, gy_moyen, n_flicks = result
    assert n_flicks == 1
    assert len(t_ref) == len(sp_moyen) == len(gy_moyen) > 0
    assert t_ref[0] == pytest.approx(-0.05, abs=0.005)
    assert t_ref[-1] == pytest.approx(0.3, abs=0.005)
    assert np.max(sp_moyen) == pytest.approx(1.0)
    assert np.max(gy_moyen) == pytest.approx(1.3)


def test_step_response_average_no_flick_and_missing_columns():
    t = np.arange(500) / 1000.0
    df = make_df(t, setpoint_roll=np.zeros(500), gyro_roll=np.zeros(500))
    assert courbe.step_response_average(df, 'roll') is None
    assert courbe.step_response_average(make_df(t), 'roll') is None
    assert courbe.step_response_average(None, 'roll') is None


def test_step_response_average_ignores_boundary_flick():
    # Flick trop proche du début pour contenir les 50 ms d'avant
    t = np.arange(100) / 1000.0
    sp = np.where(t >= 0.01, 1000.0, 0.0)
    gy = np.where(t >= 0.01, 1000.0, 0.0)
    assert courbe.step_response_average(make_df(t, setpoint_roll=sp, gyro_roll=gy),
                                        'roll') is None


# ---------------------------------------------------------------------------
# Critère 3 : fonctions de tracé existantes (non-régression)
# ---------------------------------------------------------------------------

def test_courbes_temporelle_figure_and_optional_save(full_columns_df, tmp_path):
    path = tmp_path / 'temporel.pdf'
    fig = courbe.courbes_temporelle(
        full_columns_df, 'gyro', 'gyro_unfilt_roll', 'gyro_roll', save_path=str(path))
    assert isinstance(fig, plt.Figure)
    assert path.is_file() and path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_title() == 'gyro'
    assert ax.get_xlabel() == 'temps en secondes'
    assert ax.get_ylabel() == 'y'
    assert [line.get_label() for line in ax.lines] == ['gyro_unfilt_roll', 'gyro_roll']
    np.testing.assert_allclose(ax.lines[0].get_xdata(),
                               full_columns_df['time_us'].to_numpy() / 1e6)
    np.testing.assert_allclose(ax.lines[0].get_ydata(),
                               full_columns_df['gyro_unfilt_roll'].to_numpy())

    # save_path=None : aucun fichier écrit
    before = set(os.listdir(tmp_path))
    fig2 = courbe.courbes_temporelle(full_columns_df, 'gyro', 'gyro_roll')
    assert isinstance(fig2, plt.Figure)
    assert set(os.listdir(tmp_path)) == before
    plt.close(fig2)


def test_courbe_spectre_figure_and_optional_save(tmp_path):
    df, _, _ = sine_df(freq_hz=60.0, amplitude=2.0)
    path = tmp_path / 'spectre.pdf'
    fig = courbe.courbe_spectre(df, 'gyro', 'gyro_roll', save_path=str(path))
    assert isinstance(fig, plt.Figure)
    assert path.is_file() and path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_title() == 'Spectre - gyro_roll filtré'
    assert ax.get_xlabel() == 'Fréquence (Hz)'
    assert ax.get_ylabel() == 'Magnitude'
    assert ax.get_xlim() == (0.0, 500.0)
    x, y = ax.lines[0].get_data()
    assert x[int(np.argmax(y))] == pytest.approx(60.0, abs=0.5)

    before = set(os.listdir(tmp_path))
    fig2 = courbe.courbe_spectre(df, 'gyro', 'gyro_roll')
    assert isinstance(fig2, plt.Figure)
    assert set(os.listdir(tmp_path)) == before
    plt.close(fig2)


def test_courbe_step_response_figure_and_no_flick(tmp_path):
    df = step_df(step_time_s=0.2)
    path = tmp_path / 'step.pdf'
    fig = courbe.courbe_step_response(df, 'roll', save_path=str(path))
    assert isinstance(fig, plt.Figure)
    assert path.is_file() and path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_title() == 'Step response - roll (1 flicks)'
    assert ax.get_xlabel() == 'temps (s)'
    assert ax.get_ylabel() == 'amplitude normalisée'
    labels = [line.get_label() for line in ax.lines]
    assert 'setpoint' in labels and 'gyro (moyenne)' in labels

    no_flick = make_df(np.arange(500) / 1000.0,
                       setpoint_roll=np.zeros(500), gyro_roll=np.zeros(500))
    fig_nf = courbe.courbe_step_response(no_flick, 'roll')
    assert fig_nf.axes[0].get_title() == 'Step response - roll (0 flicks)'
    plt.close(fig_nf)

    before = set(os.listdir(tmp_path))
    fig2 = courbe.courbe_step_response(df, 'roll')
    assert isinstance(fig2, plt.Figure)
    assert set(os.listdir(tmp_path)) == before
    plt.close(fig2)


def test_courbe_setpoint_gyro_uses_df_argument(tmp_path):
    t = np.arange(500) / 1000.0
    df1 = make_df(t, gyro_roll=np.sin(t), setpoint_roll=np.cos(t))
    df2 = make_df(t + 10.0, gyro_roll=np.sin(t), setpoint_roll=np.cos(t))
    path = tmp_path / 'setpoint.pdf'
    fig = courbe.courbe_setpoint_gyro(df1, 'setpoint', 'roll', save_path=str(path))
    assert isinstance(fig, plt.Figure)
    assert path.is_file() and path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_title() == 'setpoint'
    assert [line.get_label() for line in ax.lines] == ['gyro roll', 'Setpoint roll']
    np.testing.assert_allclose(ax.lines[0].get_xdata(), t)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), np.cos(t))
    plt.close(fig)

    fig2 = courbe.courbe_setpoint_gyro(df2, 'setpoint', 'roll')
    np.testing.assert_allclose(fig2.axes[0].lines[0].get_xdata(), t + 10.0)
    plt.close(fig2)

    before = set(os.listdir(tmp_path))
    fig3 = courbe.courbe_setpoint_gyro(df1, 'setpoint', 'roll')
    assert set(os.listdir(tmp_path)) == before
    plt.close(fig3)


def test_stocker_courbes_filtre_and_pid(full_columns_df, tmp_path, monkeypatch):
    """Les fonctions de stockage produisent toujours les figures attendues."""
    for sub in ('courbe/temporelle/gyro', 'courbe/temporelle/setpoint',
                'courbe/spectrale/gyro', 'courbe/spectrale/d-term',
                'courbe/step_response'):
        (tmp_path / sub).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    figs_filtre = courbe.stocker_courbes_filtre(full_columns_df)
    assert len(figs_filtre) == 8
    assert all(isinstance(fig, plt.Figure) for fig in figs_filtre)
    for path in [
        'courbe/temporelle/gyro/figure_gyro_roll.pdf',
        'courbe/temporelle/gyro/figure_gyro_pitch.pdf',
        'courbe/temporelle/gyro/figure_gyro_yaw.pdf',
        'courbe/spectrale/gyro/figure_gyro_roll.pdf',
        'courbe/spectrale/gyro/figure_gyro_pitch.pdf',
        'courbe/spectrale/gyro/figure_gyro_yaw.pdf',
        'courbe/spectrale/d-term/figure_d_roll.pdf',
        'courbe/spectrale/d-term/figure_d_pitch.pdf',
    ]:
        assert (tmp_path / path).is_file() and (tmp_path / path).stat().st_size > 0

    figs_pid = courbe.stocker_courbes_pid(full_columns_df)
    assert len(figs_pid) == 3
    assert all(isinstance(fig, plt.Figure) for fig in figs_pid)
    for path in [
        'courbe/step_response/figure_roll.pdf',
        'courbe/step_response/figure_pitch.pdf',
        'courbe/temporelle/setpoint/figure_setpoint_roll.pdf',
    ]:
        assert (tmp_path / path).is_file() and (tmp_path / path).stat().st_size > 0
