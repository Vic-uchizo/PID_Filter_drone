"""Tests de l'interface Tkinter (app.py / main.py) sans ouvrir de fenêtre."""

import inspect
import os
import subprocess
import sys
from unittest.mock import MagicMock

import matplotlib
import matplotlib.pyplot as plt
import pytest

import app as app_module

from conftest import ROOT

matplotlib.use('Agg')

SAMPLE = os.path.join(ROOT, 'fichier test', 'btfl_all_2.bbl')
EXPECTED_TABS = ('gyro', 'spectra', 'dterm', 'step', 'setpoint')


def _last_status(app):
    return app.status_label.config.call_args.kwargs.get('text', '')


@pytest.fixture
def fake_app():
    """Instance logique de App sans initialiser Tk (aucune fenêtre créée)."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(app_module, 'FigureCanvasTkAgg', MagicMock())
    monkeypatch.setattr(app_module, 'NavigationToolbar2Tk', MagicMock())
    inst = app_module.App.__new__(app_module.App)
    inst.df = None
    inst.analyse = {}
    inst.recommandations = []
    inst.tab_keys = [key for key, _ in app_module.TAB_LABELS]
    inst.tabs = {key: MagicMock() for key in inst.tab_keys}
    inst.rendered_tabs = set()
    inst.tab_figures = {key: [] for key in inst.tab_keys}
    inst.file_label = MagicMock()
    inst.status_label = MagicMock()
    inst.notebook = MagicMock()
    inst.analyse_text = MagicMock()
    inst.recommandations_text = MagicMock()
    yield inst
    monkeypatch.undo()


def test_app_import_does_not_start_main_loop(tmp_path):
    """Importer app.py et main.py n'appelle ni mainloop ni main()."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "import tkinter as tk\n"
        "tk.Tk.mainloop = lambda self: print('MAINLOOP_CALLED')\n"
        "import app\n"
        "app.main = lambda: print('MAIN_CALLED')\n"
        "import main\n"
        "print('IMPORT_OK')\n"
        "print(hasattr(app.App, 'load_file'))\n"
    )
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    proc = subprocess.run(
        [sys.executable, '-c', code],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'IMPORT_OK' in proc.stdout
    assert 'True' in proc.stdout
    assert 'MAINLOOP_CALLED' not in proc.stdout
    assert 'MAIN_CALLED' not in proc.stdout


def test_documented_api_and_tab_order():
    assert issubclass(app_module.App, __import__('tkinter').Tk)
    for name in ('__init__', 'load_file', 'show_plot'):
        assert hasattr(app_module.App, name) and callable(getattr(app_module.App, name))
    assert callable(app_module.main)
    assert tuple(inspect.signature(app_module.App.load_file).parameters) == ('self', 'path')
    assert tuple(inspect.signature(app_module.App.show_plot).parameters) == ('self', 'tab_key')
    assert tuple(dict(app_module.TAB_LABELS).keys()) == EXPECTED_TABS
    assert list(inspect.signature(app_module.main).parameters) == []


def test_load_file_invalid_path(fake_app, tmp_path):
    bad = str(tmp_path / 'fichier_inexistant.bbl')
    fake_app.load_file(bad)
    assert 'Erreur de chargement' in _last_status(fake_app)
    assert fake_app.analyse == {}
    assert fake_app.recommandations == []
    assert fake_app.df is None


@pytest.mark.parametrize('bad_path', ['', None, 123])
def test_load_file_invalid_types_do_not_crash(fake_app, bad_path):
    fake_app.load_file(bad_path)
    assert 'Erreur de chargement' in _last_status(fake_app)


def test_load_file_real_sample_smoke(fake_app):
    """Smoke test : chargement d'un vrai .bbl, analyse et recommandations."""
    assert os.path.isfile(SAMPLE)
    fake_app.load_file(SAMPLE)
    assert fake_app.df is not None and len(fake_app.df) > 0
    assert isinstance(fake_app.analyse, dict)
    assert 'n_samples' in fake_app.analyse
    assert isinstance(fake_app.recommandations, list)
    assert fake_app.recommandations
    assert 'Chargé' in _last_status(fake_app)
    assert fake_app.file_label.config.call_args.kwargs['text'] == os.path.basename(SAMPLE)
    fake_app.notebook.select.assert_called_once_with(fake_app.tabs['gyro'])
    assert 'gyro' in fake_app.rendered_tabs
    assert len(fake_app.tab_figures['gyro']) == 3
    assert all(len(fig.axes) == 1 for fig in fake_app.tab_figures['gyro'])


def test_show_plot_renders_all_tabs_lazily(fake_app, full_columns_df):
    fake_app.df = full_columns_df
    expected_counts = {'gyro': 3, 'spectra': 3, 'dterm': 2, 'step': 2, 'setpoint': 1}
    for key in EXPECTED_TABS:
        fake_app.show_plot(key)
        assert key in fake_app.rendered_tabs
        assert len(fake_app.tab_figures[key]) == expected_counts[key]
        assert f'Courbes affichées : {key}' == _last_status(fake_app)

    # un onglet inconnu ou déjà rendu est sans effet
    fake_app.show_plot('inexistant')
    fake_app.show_plot('gyro')
    assert set(fake_app.rendered_tabs) == set(EXPECTED_TABS)


def test_show_plot_without_data_is_noop(fake_app):
    fake_app.show_plot('gyro')
    assert fake_app.rendered_tabs == set()
    assert fake_app.tab_figures['gyro'] == []


def test_load_file_clears_previous_figures(fake_app, full_columns_df):
    fake_app.df = full_columns_df
    fake_app.show_plot('gyro')
    old_figures = list(fake_app.tab_figures['gyro'])
    assert all(plt.fignum_exists(fig.number) for fig in old_figures)

    fake_app.load_file(SAMPLE)
    assert 'Chargé' in _last_status(fake_app)
    assert fake_app.rendered_tabs == {'gyro'}
    new_figures = fake_app.tab_figures['gyro']
    assert len(new_figures) == 3
    assert all(old not in new_figures for old in old_figures)
    assert len(plt.get_fignums()) == 3  # seules les 3 nouvelles figures gyro subsistent
