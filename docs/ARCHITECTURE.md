# Architecture — PID / Filter Toolbox (V1 minimal)

## Goal & scope

A minimal, working V1 Python tool to load a Betaflight blackbox `.bbl` log, display the
existing plots, compute a small set of objective metrics, and show cautious filter/PID
recommendations. Complexity (motor/RPM analysis, advanced PID metrics, parameter sweeps)
comes in later versions.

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

Plot titles, labels, limits, and data shown remain unchanged.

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

`analyze` must work on a DataFrame with as few as 1 row: `duration_s`, `sample_rate_hz`,
`dominant_freq_hz`, `dominant_mag` and `step_overshoot_pct` are `None`, `flick_counts` are
`0`, and `noise_ratio` follows its RMS formula when both gyro columns are present with a
non-zero denominator (otherwise `None`).

## Milestone 2 — `recommendation.py`

```python
def recommend(analysis: dict) -> list[dict]:
    """Deterministic, cautious rules. No I/O, no plotting, no randomness.

    Each item: {"topic": "filter"|"pid"|"data",
                "severity": "info"|"warn",
                "title": str,
                "message": str,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
    Messages are in French to match the project.
    """
```

Rules (only fire when the required metric is not `None`):

| Condition | Topic | Severity | Advice |
|---|---|---|---|
| `duration_s is None` or `n_samples < 100` or `sample_rate_hz is None` | data | info | Log trop court : FFT / step response non fiables, enregistrer un vol plus long |
| `flick_counts['roll'] + flick_counts['pitch'] == 0` | data | info | Aucun flick détecté : faire un test de flick pour activer l'analyse step response |
| `noise_ratio[axe] > 3.0` (roll/pitch/yaw) | filter | warn | Filtrage gyro fort sur `<axe>` (ratio X) : excès de délai possible, réduire le bruit à la source / revoir le lowpass prudemment |
| `dominant_freq_hz['gyro_' + axe] > 150` or `dominant_freq_hz['d_' + axe] > 150` | filter | warn | Pic vibratoire à `<f>` Hz : envisager un notch / lowpass adapté, vérifier `spectra` / `dterm` |
| `step_overshoot_pct[axe] > 20` (roll/pitch) | pid | warn | Overshoot <X>% sur `<axe>` : revoir P/D progressivement, vérifier le filtre D, ouvrir `step` |
| always (last item) | data | info | Rappel : changer un seul réglage à la fois, re-logger et comparer ; conseils à valider en vol |

Rules evaluate all axes in fixed order (`roll`, `pitch`, `yaw`) so output order is
deterministic. A metric equal to `None` simply skips its rule.

## Milestone 3 — `app.py` (Tkinter UI)

```python
class App(tk.Tk):
    def __init__(self) -> None: ...
    def load_file(self, path: str) -> None: ...
    def show_plot(self, tab_key: str) -> None: ...

def main() -> None: ...
```

Layout:
- Top bar: button `Charger un .bbl` (`filedialog.askopenfilename`, filter `*.bbl`), label
  with selected filename, status label (errors shown here, never a traceback dialog).
- Main area (left): `ttk.Notebook` with 5 tabs in fixed order, each hosting a
  `FigureCanvasTkAgg` + `NavigationToolbar2Tk` (zoom/pan, Blackbox Explorer style):
  - `gyro`: `courbes_temporelle(df, 'gyro', 'gyro_unfilt_roll', 'gyro_roll')`,
    pitch and yaw equivalents (3 stacked subplots or 3 canvases in one frame).
  - `spectra`: `courbe_spectre(df, 'gyro', 'gyro_roll' | 'gyro_pitch' | 'gyro_yaw')`.
  - `dterm`: `courbe_spectre(df, 'd-term', 'd_roll' | 'd_pitch')`.
  - `step`: `courbe_step_response(df, 'roll')`, `courbe_step_response(df, 'pitch')`.
  - `setpoint`: `courbe_setpoint_gyro(df, 'setpoint', 'roll')`.
  Plots are rendered **lazily** on tab selection (`show_plot`) to keep loading fast.
- Right panel: two read-only `tk.Text` widgets, `Analyse` (formatted key metrics from
  `analyze`) and `Recommandations` (formatted `recommend` items, with their `related_plot`
  tab name so the user can jump to the corresponding curve).
- `load_file(path)`: calls `mise_en_dataframe(path, COLUMN)` → `analyze(df)` →
  `recommend(analysis)`, updates status, clears previous figures, resets the notebook to
  the first tab. Exceptions from parsing are caught and displayed in the status label.
- `main.py` becomes `from app import main; if __name__ == "__main__": main()`.

Explicit non-goals for V1: motor/RPM FFT, PID P/I/D term curves, sliders for filter
cutoffs, PDF export from the UI, multi-log comparison, threshold configuration UI.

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
5. `analyze(df)` returns all documented keys, handles missing columns, zero flicks, short
   logs (1 row), and zero-amplitude signals without raising; `noise_ratio` equals the
   exact amplitude ratio on a synthetic signal; `step_overshoot_pct` is `None` with no
   flicks and `>= 0` otherwise.
6. `recommend(analysis)` is deterministic, returns dicts with the 5 required keys, skips
   rules when metrics are `None`, fires the documented rules when thresholds are crossed,
   and always ends with the cautious reminder.
7. `app.py` imports without starting a Tk main loop; `App` exposes `__init__`,
   `load_file(path)`, `show_plot(tab_key)`; `load_file` handles an invalid path gracefully
   (status message, no crash). GUI event loop is not required to be exercised by unit tests.
