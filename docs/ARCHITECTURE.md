# Architecture — PID / Filter Toolbox (V1, iterative)

## Goal & scope

A minimal, working V1 Python tool to load a Betaflight blackbox `.bbl` log, display the
existing plots, compute a small set of objective metrics, and show cautious filter/PID
recommendations. Iteration 3 adds contextual help, more useful plots (PID terms, motors,
eRPM / motor-related spectrum, full setpoint-vs-gyro), and a user time-range selection
tool. More advanced tuning (multi-log compare, auto-tune, parameter sweep) comes later.

Constraints from `AGENTS.md` and the user:
- Python only.
- Reuse existing functions; modify existing code only with a stated reason.
- No new third-party dependency except the chosen UI.
- Inspiration: Blackbox Explorer (tabbed plots, zoom/pan) and PID Toolbox (FFT peaks,
  step response, rule-based advice). V1 implements only the small subset below.

## Interface choice: Tkinter

**Tkinter** (Python standard library) + `matplotlib.backends.backend_tkagg`.
Rationale: zero new dependency (satisfies "no new dependency except the chosen interface"),
minimal code, and `courbe.py` already uses the `TkAgg` backend. Streamlit would add a
dependency and a web-server model unnecessary for a local single-log V1.

Existing dependencies kept: `pandas`, `orangebox`, `matplotlib`, `numpy`, `scipy`.

## File layout

| File | Status | Responsibility |
|---|---|---|
| `bbl_parser.py` | **unchanged** | `COLUMN` mapping and `mise_en_dataframe(chemin, COLUMN) -> pd.DataFrame` |
| `courbe.py` | minimal edits | Existing plot functions + 3 pure helpers shared with analysis |
| `analysis.py` | new | Milestone 1: pure metrics computation from a DataFrame |
| `recommendation.py` | new | Milestone 2: deterministic rule-based advice from metrics |
| `app.py` | new | Milestone 3: Tkinter UI (file picker, tabbed plots, metrics, recommendations) |
| `main.py` | minimal edit | Entry point: calls `app.main()` |

`README.md` describes an aspirational Dash layout; V1 deliberately does **not** follow it
(Dash would be an extra dependency and contradicts "minimal V1").

## Existing API to reuse (do not rewrite)

- `bbl_parser.mise_en_dataframe(chemin, COLUMN) -> pd.DataFrame`: parses `.bbl` via
  `orangebox.Parser`, renames columns with `COLUMN`. No changes.
- `courbe.courbes_temporelle(df_donnees, type, axe_y, axe_y_2=None) -> matplotlib.figure.Figure`
- `courbe.courbe_spectre(df_donnees, type, axe_y) -> matplotlib.figure.Figure`
- `courbe.courbe_step_response(df_donnees, axe, seuil_derivee=500, avant_ms=50, apres_ms=300) -> matplotlib.figure.Figure`
- `courbe.courbe_setpoint_gyro(df, type, axe) -> matplotlib.figure.Figure`
- `courbe.stocker_courbes_filtre()`, `courbe.stocker_courbes_pid()`

### Minimal justified edits to `courbe.py`

1. **Remove import-time side effects.** Currently `chemin = "fichier test/btfl_all_2.bbl"`
   and `df_donnees = mise_en_dataframe(chemin, COLUMN)` execute on import, hardcoding a log
   path and breaking imports from another working directory. Move them into
   `if __name__ == "__main__":` and pass the DataFrame as an explicit first argument to
   `stocker_courbes_filtre(df_donnees, ...)` / `stocker_courbes_pid(df_donnees, ...)`.
2. **Optional saving.** Each plot function currently always calls `fig.savefig(...)` to
   hardcoded paths under `courbe/`, which would write files whenever the UI renders a
   plot. Add `save_path: str | None = None`; save only when `save_path` is not `None`.
   `__main__` / `stocker_*` pass the original paths so existing figure output is preserved.
3. **Fix `courbe_setpoint_gyro`** to take `x` from its `df` parameter instead of the
   removed module-level `df_donnees`.
4. **Remove `matplotlib.use('TkAgg')`** from `courbe.py` (forcing a GUI backend on import
   breaks headless tests and library reuse); call it at the very top of `app.py` before
   any `pyplot` import instead.
5. **Extract 3 pure helpers** (moving existing code verbatim, no algorithm change) so
   `analysis.py` never duplicates signal-processing logic:
   - `detect_flicks(df, axe, seuil_derivee=500) -> np.ndarray`: indices where
     `|gradient(setpoint_axe, dt)| > seuil_derivee`, keeping one detection per 100 ms.
     Used by `courbe_step_response` and `analysis.analyze`.
   - `compute_spectrum(df, axe) -> tuple[np.ndarray, np.ndarray]`: `(freqs, magnitude)`
     from `rfftfreq`/`rfft` on the mean-centred `axe` column with `dt` from `time_us`.
     Used by `courbe_spectre` and `analysis.analyze`.
   - `step_response_average(df, axe, seuil_derivee=500, avant_ms=50, apres_ms=300) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None`:
     returns `(t_ref, sp_moyen, gy_moyen, n_flicks)` as plotted by
     `courbe_step_response`, or `None` when no valid flick window exists.
     Used by `courbe_step_response` and `analysis.analyze`.

Iteration 3 additive helpers (new, no change to existing behaviour):
- `courbe_multi_lignes(df, title, columns, labels=None, save_path: str | None = None, xlabel='temps en secondes', ylabel='y') -> matplotlib.figure.Figure`:
  plots each column present in `df` against `time_us/1e6` on one figure. Silently skips
  missing columns; if none are present draws an empty axes with the title and a small
  "données absentes" annotation (no exception).
- `courbe_erpm_vibration(df, save_path: str | None = None) -> matplotlib.figure.Figure`:
  plots `abs(eRPM_k) / 60` (Hz, motor shaft frequency proxy) over time for available
  `rpm_0..rpm_3` columns; if no eRPM columns exist returns a figure with a clear
  "données eRPM absentes" annotation (no crash). This is a simple time-domain view;
  frequency content is shown via `courbe_spectre(df, 'erpm', 'rpm_k')`.

Plot titles, labels, limits, and data shown remain unchanged for existing functions.

## Milestone 1 — `analysis.py`

Pure functions, no I/O, no matplotlib, no global state. All inputs are DataFrames from
`mise_en_dataframe`. Missing columns or degenerate data yield `None` (or empty dict/list),
never an exception.

```python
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
```

Definitions:
- `noise_ratio[axe] = rms(gyro_unfilt_{axe}) / rms(gyro_{axe})` (None if denominator is 0
  or either column is missing): how much the gyro lowpass attenuates noise.
- `dominant_freq_hz[col]` = frequency in `[0, 500]` Hz of the maximum magnitude from
  `compute_spectrum(df, col)`; `dominant_mag[col]` is that magnitude. None if the spectrum
  is empty or the column is missing.
- `step_overshoot_pct[axe]` = `max(0.0, (max(gy_moyen) - 1.0) * 100)` from
  `step_response_average(df, axe)` (setpoint is normalised to peak 1.0); None if no
  flick window is available.
- `flick_counts[axe]` = length of `detect_flicks(df, axe)`.
- `oscillation[axe]` (iteration 2, needed for the oscillation flag): from
  `compute_spectrum(df, f'gyro_{axe}')`, with `mag2 = magnitude ** 2`,
  `band_ratio = sum(mag2[5 <= freqs <= 80]) / sum(mag2[freqs <= 500])`,
  `peak_freq_hz` = frequency of the maximum magnitude in `[5, 80]` Hz,
  `peak_mag` = that magnitude. `None` (or `{'band_ratio': None, ...}`) when the spectrum
  is empty, the column is missing, or total energy in `[0, 500]` Hz is 0. This detects
  sustained low/mid-frequency gyro oscillation (a heuristic flag to confirm on the plots).

`analyze` must work on a DataFrame with as few as 1 row: `duration_s`, `sample_rate_hz`,
`dominant_freq_hz`, `dominant_mag`, `step_overshoot_pct` and `oscillation` values are
`None`, `flick_counts` are `0`, and `noise_ratio` follows its RMS formula when both gyro
columns are present with a non-zero denominator (otherwise `None`).

### Selection / user analysis tool (iteration 3)

```python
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
```

This powers the UI "select from one point to another" feature and gives the user concrete
numbers (tracking error, RMS, peak-to-peak) to compare before/after a tune.

## Milestone 2 — `recommendation.py` (flag-driven, per `AGENTS.md`)

`AGENTS.md` now requires: **first raise flags for obvious problems** (overshoot,
oscillations, gyro filter too high, …), then give **automatic responses based on data**
("if overshoot → recommendation 1, …"). No I/O, no plotting, no randomness; messages in
French.

```python
def detect_flags(analysis: dict) -> list[dict]:
    """Obvious problem flags detected from analysis metrics.

    Each item: {"flag": str, "topic": "filter"|"pid"|"data",
                "severity": "info"|"warn", "title": str,
                "metric": str, "value": float|int|None,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
    """

def recommend(analysis: dict) -> list[dict]:
    """Automatic numbered recommendation per detected flag, in the exact same order.

    Each item: {"number": int|None, "flag": str|None,
                "topic": "filter"|"pid"|"data",
                "severity": "info"|"warn",
                "title": str, "message": str,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
    `number` = 1..N for flag responses, `None` for the final cautious reminder.
    `recommend(analysis)[i]['flag'] == detect_flags(analysis)[i]['flag']` for i < N.
    """
```

Flag detection order (fixed & deterministic; axis order `roll`, `pitch`, `yaw` inside each
group; a metric equal to `None` skips its flag):

| Order | Flag code | Condition | Topic | Severity | Automatic recommendation (`number = 1..N`) |
|---|---|---|---|---|---|
| 1 | `SHORT_LOG` | `duration_s is None` or `n_samples < 100` or `sample_rate_hz is None` | data | info | Enregistrer un vol plus long (FFT / step response non fiables) |
| 2 | `NO_FLICKS` | `flick_counts['roll'] + flick_counts['pitch'] == 0` | data | info | Faire un test de flick pour activer l'analyse step response |
| 3 | `OVERSHOOT_{AXE}` | `step_overshoot_pct[axe] > 20` (roll, pitch) | pid | warn | Overshoot : revoir P/D progressivement, vérifier le filtre D, ouvrir `step` |
| 4 | `OSCILLATION_{AXE}` | `oscillation[axe]['band_ratio'] > 0.50` (roll, pitch) | pid | warn | Oscillation 5–80 Hz : réduire P ou augmenter D prudemment, vérifier délai du filtre gyro, ouvrir `setpoint` |
| 5 | `GYRO_FILTER_HIGH_{AXE}` | `noise_ratio[axe] > 3.0` (roll, pitch, yaw) | filter | warn | Filtrage gyro fort (ratio X) : excès de délai possible, réduire le bruit à la source / revoir le lowpass prudemment, ouvrir `gyro` |
| 6 | `VIBRATION_PEAK_{AXE}` | `dominant_freq_hz['gyro_'+axe] > 150` or `dominant_freq_hz['d_'+axe] > 150` (roll, pitch, yaw; keep the highest peak and its plot `spectra`/`dterm`) | filter | warn | Pic vibratoire à `<f>` Hz : envisager un notch / lowpass adapté, ouvrir le spectre correspondant |
| last | `None` | always (appended after all numbered items) | data | info | Rappel : changer un seul réglage à la fois, re-logger et comparer ; conseils à valider en vol |

So `detect_flags` gives the user the list of obvious problems first, and `recommend` turns
each flag into a numbered automatic response (1, 2, …) in the same order, plus the final
caution reminder.

## Milestone 3 — `app.py` (Tkinter UI)

```python
class App(tk.Tk):
    def __init__(self) -> None: ...
    def load_file(self, path: str) -> None: ...
    def show_plot(self, tab_key: str) -> None: ...
    def show_help(self) -> None: ...          # iteration 3: '?' button
    def set_selection(self, t_min_s: float | None, t_max_s: float | None) -> None: ...

def main() -> None: ...
```

Layout:
- Top bar: button `Charger un .bbl` (`filedialog.askopenfilename`, filter `*.bbl`), label
  with selected filename, a `?` help button (calls `show_help()`), a selection label
  (`Sélection : log entier` or `t_min..t_max s`), and status label (errors shown here,
  never a traceback dialog).
- Main area (left): `ttk.Notebook` with 9 tabs in fixed order. **Each tab is a scrollable
  container** (iteration 2): a `tk.Canvas` + vertical `ttk.Scrollbar`, with an inner
  `ttk.Frame` registered via `create_window`, `scrollregion` updated on `<Configure>` and
  after rendering, and mouse-wheel binding (`<MouseWheel>`, plus `<Button-4>`/`<Button-5>`
  on Linux). Figures are packed with `expand=False` at their natural size so **all** plots
  in a tab are reachable by scrolling.
  Each figure row hosts a `FigureCanvasTkAgg` + `NavigationToolbar2Tk` (zoom/pan,
  Blackbox Explorer style):
  - `gyro`: `courbes_temporelle(df, 'gyro', 'gyro_unfilt_roll', 'gyro_roll')`,
    pitch and yaw equivalents (3 figures stacked vertically).
  - `spectra`: `courbe_spectre(df, 'gyro', 'gyro_roll' | 'gyro_pitch' | 'gyro_yaw')`.
  - `dterm`: `courbe_spectre(df, 'd-term', 'd_roll' | 'd_pitch')`.
  - `step`: `courbe_step_response(df, 'roll')`, `courbe_step_response(df, 'pitch')`.
  - `setpoint`: `courbe_setpoint_gyro(df, 'setpoint', 'roll' | 'pitch' | 'yaw')` (3 figs).
  - `pidsum` (iteration 3): PID term traces per axis via
    `courbes_temporelle(df, 'pid_<axe>', 'p_<axe>', 'i_<axe>')` plus
    `courbe_composant(df, 'pid_<axe>', ['d_<axe>', 'f_<axe>'])` for axes that have them
    (roll/pitch: P,I,D,F; yaw: P,I,F as available). Plots skip a missing column gracefully.
  - `motors` (iteration 3): `courbes_temporelle(df, 'motors', 'motor_0'..'motor_3')`
    (or one figure per pair) and throttle `courbes_temporelle(df, 'throttle', 'setpoint_throttle'|'rc_throttle')`.
  - `erpm` (iteration 3): `courbe_spectre(df, 'erpm', 'rpm_0'..'rpm_3')` when present,
    and a motor-vibration frequency helper plot `courbe_erpm_vibration(df)` showing the
    estimated motor fundamental band (rpm/60 * nb_poles/2) over time + its spectrum; if
    eRPM columns are absent show a clear "données eRPM absentes" message (no crash).
  - `rc` (iteration 3): RC command traces `courbes_temporelle(df, 'rc', 'rc_roll','rc_pitch','rc_yaw','rc_throttle')`.
  Plots are rendered **lazily** on tab selection (`show_plot`) to keep loading fast.
- **Time-range selection (iteration 3):** on time-domain tabs (`gyro`, `setpoint`,
  `pidsum`, `motors`, `rc`) `show_plot` attaches a `matplotlib.widgets.SpanSelector`
  (`direction='horizontal'`, `useblit=True`) to each time-axis figure. On selection it
  calls `set_selection(t_min_s, t_max_s)` which stores the range, updates the selection
  label, and fills the `Sélection` text panel with stats computed by
  `analysis.selection_stats(df, t_min_s, t_max_s)` (duration, n_samples, per-axis
  min/max/mean/RMS/peak-to-peak for gyro & setpoint, mean absolute tracking error
  |gyro-setpoint|). A small "Réinitialiser sélection" button clears the range
  (`set_selection(None, None)`). Selection never mutates `self.df` and never re-runs
  recommendations unless the user explicitly clicks "Analyser la sélection" (which
  computes `analyze`/flags/recommend on the sliced df and shows the result in the
  panels, labelled "sur la sélection").
- **`?` help:** `show_help()` opens a `tk.Toplevel` (or `messagebox`-sized window) with a
  scrollable read-only `Text` describing the *currently selected tab*: what the curve
  represents, how to read it, and what to look for (good/bad signs). Help text is a
  static dict keyed by tab key in `app.py` (French, concise, inspired by Blackbox
  Explorer / PID Toolbox). No network, no new dependency.
- Right panel: four read-only `tk.Text` widgets:
  1. `Analyse` — formatted key metrics from `analyze` (including oscillation band ratio).
  2. `Flags` — the obvious problems from `detect_flags(self.analyse)`, one line per flag
     (`[WARN]/[INFO] <title>` + measured value), or `Aucun flag obvious détecté`.
  3. `Recommandations` — numbered automatic responses from `recommend(self.analyse)`
     (`Recommandation 1 : ...`, …) followed by the cautious reminder, with clickable
     links on `related_plot` tab names.
  4. `Sélection` — selection range and stats from `selection_stats` (or "aucune sélection").
- `load_file(path)`: calls `mise_en_dataframe(path, COLUMN)` → `analyze(df)` →
  `detect_flags(analysis)` → `recommend(analysis)`, clears selection, updates status,
  clears previous figures and scroll containers, resets the notebook to the first tab.
  Exceptions from parsing are caught and displayed in the status label.
- `main.py` becomes `from app import main; if __name__ == "__main__": main()`.

Explicit non-goals (this pass): auto-tune, multi-log comparison, parameter sweep, filter
cutoff sliders, PDF export from the UI. eRPM/motor spectrum is in scope for iteration 3
(only when eRPM columns exist; otherwise the tab shows "données eRPM absentes").

## Acceptance criteria

1. `bbl_parser.py` is unchanged; `mise_en_dataframe` still works on the sample `.bbl`
   files in `fichier test/`.
2. Importing `courbe.py` loads **no** file, creates **no** figure, opens **no** window,
   and does not force the Matplotlib backend.
3. Existing `courbe.py` functions keep their names and produce the same figures (with
   identical labels/limits/data) when given a DataFrame and a `save_path`; with
   `save_path=None` they write nothing to disk. `courbe_setpoint_gyro` uses its `df` arg.
4. `detect_flicks`, `compute_spectrum`, `step_response_average` behave identically to the
   code they replace (synthetic sine at known frequency → dominant peak at that frequency;
   synthetic step → flick detected and step response averaged).
5. `analyze(df)` returns all documented keys (including `oscillation`), handles missing
   columns, zero flicks, short logs (1 row), and zero-amplitude signals without raising;
   `noise_ratio` equals the exact amplitude ratio on a synthetic signal;
   `step_overshoot_pct` is `None` with no flicks and `>= 0` otherwise;
   `oscillation['roll']['band_ratio']` ≈ 1.0 on a 20 Hz pure sine and ≈ 0 on a 200 Hz
   pure sine, and is `None` on zero-amplitude/missing-column data.
6. `detect_flags(analysis)` returns deterministic flags in the documented order with the 7
   required keys; skips flags when metrics are `None`; fires `OVERSHOOT_{AXE}`,
   `OSCILLATION_{AXE}`, `GYRO_FILTER_HIGH_{AXE}`, `VIBRATION_PEAK_{AXE}`, `NO_FLICKS`,
   `SHORT_LOG` at their exact thresholds (boundary values excluded).
7. `recommend(analysis)` is deterministic, returns dicts with the 7 required keys, has
   `number = 1..N` matching `detect_flags` one-to-one in the same order and same `flag`
   codes, gives concrete data-driven advice for each flag, and always ends with the
   cautious reminder (`number = None`, `flag = None`).
8. `app.py` imports without starting a Tk main loop; `App` exposes `__init__`,
   `load_file(path)`, `show_plot(tab_key)`, `show_help()`, `set_selection(t_min_s, t_max_s)`,
   `flags_text`, `recommandations_text`; `load_file` handles an invalid path gracefully
   (status message, no crash) and populates `Analyse`, `Flags` and `Recommandations`.
   GUI event loop is not required to be exercised by unit tests.
9. Each notebook tab is scrollable: `show_plot` creates a `tk.Canvas` + vertical
   `ttk.Scrollbar` + inner frame, binds mouse wheel and `<Configure>` scrollregion update,
   packs every figure at natural size (`expand=False`), and updates `scrollregion` after
   rendering so all figures in a tab are reachable. `_clear_plots` removes scroll
   containers and closes figures on reload.
10. Iteration 3 plots: `courbe_multi_lignes` plots only columns present and annotates
    "données absentes" when none are; `courbe_erpm_vibration` handles absent eRPM columns
    without crashing. `setpoint` tab shows roll/pitch/yaw; `pidsum` shows P/I/D/F where
    present; `motors` shows motors + throttle; `erpm` shows eRPM time + spectrum or a
    clear "données eRPM absentes" message; `rc` shows rc command channels.
11. Selection tool: on a time-domain tab, dragging a horizontal range calls
    `set_selection(t_min_s, t_max_s)` and the `Sélection` panel shows
    `selection_stats` (duration, n_samples, per-axis gyro/setpoint min/max/mean/RMS/ptp
    and `tracking_mae`); "Réinitialiser sélection" restores `None,None`. `selection_stats`
    handles missing columns and an empty/invalid window without raising.
12. `?` help: `show_help()` opens contextual help for the current tab (static text, no
    network) describing what the curve means and what to look for.
