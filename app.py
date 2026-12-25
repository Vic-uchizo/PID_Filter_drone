import matplotlib
matplotlib.use('TkAgg')

import os
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import SpanSelector
import matplotlib.pyplot as plt

from bbl_parser import mise_en_dataframe, COLUMN
import analysis
import courbe
import recommendation


TAB_LABELS = (
    ('gyro', 'Gyro'),
    ('spectra', 'Spectres'),
    ('dterm', 'D-term'),
    ('step', 'Step response'),
    ('setpoint', 'Setpoint / Gyro'),
    ('pidsum', 'PID terms'),
    ('motors', 'Motors'),
    ('erpm', 'eRPM'),
    ('rc', 'RC'),
)

TIME_DOMAIN_TABS = {'gyro', 'setpoint', 'pidsum', 'motors', 'rc'}

HELP_TEXT = {
    'gyro': (
        "GYRO (temporel)\n\n"
        "Ce que c'est : mesure de la rotation réelle du drone (gyro filtré) comparée au gyro non filtré, pour chaque axe (roll/pitch/yaw).\n\n"
        "À regarder :\n"
        "- Bruit haute fréquence visible sur la courbe non filtrée.\n"
        "- La courbe filtrée doit suivre le mouvement sans trop de retard ni de 'buzz'.\n"
        "- Des oscillations régulières après un coup de stick indiquent un souci de PID/filtre.\n"
        "Astuce : comparez gyro filtré vs non filtré pour juger l'efficacité du filtrage."
    ),
    'spectra': (
        "SPECTRES GYRO (FFT)\n\n"
        "Ce que c'est : répartition de l'énergie du gyro en fonction de la fréquence (Hz).\n\n"
        "À regarder :\n"
        "- Pics étroits = vibrations (moteurs, hélices, résonance frame).\n"
        "- Bosse large = bruit moteur/propwash.\n"
        "- Un pic dominant > 150 Hz signale souvent une vibration mécanique à traiter (équilibrage, soft-mount, notch).\n"
        "Astuce : un spectre 'propre' descend rapidement sans gros pics isolés."
    ),
    'dterm': (
        "SPECTRE D-TERM\n\n"
        "Ce que c'est : spectre du terme D (dérivé) qui amplifie fortement le bruit haute fréquence.\n\n"
        "À regarder :\n"
        "- Pics HF marqués = D bruité, peut chauffer les moteurs.\n"
        "- Si le pic D est très haut, envisager un filtre D plus adapté ou réduire le bruit à la source.\n"
        "Astuce : comparer avec le spectre gyro pour voir ce que le D amplifie."
    ),
    'step': (
        "STEP RESPONSE\n\n"
        "Ce que c'est : réponse moyenne du gyro à des changements brusques de setpoint (flicks), normalisée.\n\n"
        "À regarder :\n"
        "- Overshoot (> 1.0) : dépassement, souvent trop de P ou pas assez de D.\n"
        "- Montée lente : manque de P ou filtre trop retardé.\n"
        "- Oscillation après le front : P/D à ajuster.\n"
        "Astuce : une bonne réponse monte vite, dépasse peu (< ~10-20%) et se stabilise."
    ),
    'setpoint': (
        "SETPOINT / GYRO (suivi)\n\n"
        "Ce que c'est : comparaison directe du setpoint demandé et du gyro mesuré sur le temps (roll/pitch/yaw).\n\n"
        "À regarder :\n"
        "- Le gyro doit suivre le setpoint avec peu de retard.\n"
        "- Écart persistant = tracking faible (P faible, saturation, filtrage excessif).\n"
        "- Oscillations autour du setpoint = instabilité (P trop haut / D inadapté).\n"
        "Astuce : utilisez la sélection temporelle pour mesurer l'erreur de suivi sur un segment."
    ),
    'pidsum': (
        "PID TERMS (P / I / D / F)\n\n"
        "Ce que c'est : contribution de chaque terme du PID dans le temps (roll/pitch/yaw).\n\n"
        "À regarder :\n"
        "- P : réagit à l'erreur instantanée; trop élevé => oscillations rapides.\n"
        "- I : corrige l'erreur résiduelle; trop élevé => lente oscillation/overshoot.\n"
        "- D : amortit; trop élevé => bruit moteur / chaleur (surtout si D bruité).\n"
        "- F (feedforward) : anticipe le setpoint; aide le suivi sans augmenter l'overshoot comme P.\n"
        "Astuce : si D est très bruité, regardez aussi l'onglet D-term/spectres."
    ),
    'motors': (
        "MOTORS / THROTTLE\n\n"
        "Ce que c'est : sorties moteurs (motor_0..3) et commande gaz (throttle) dans le temps.\n\n"
        "À regarder :\n"
        "- Saturation (un moteur collé en haut/bas) = manque de marge de contrôle.\n"
        "- Déséquilibre entre moteurs = problème mécanique, centre de gravité ou vibration.\n"
        "- Oscillation des moteurs en croisière = bruit PID ou vibrations.\n"
        "Astuce : corréler avec gyro/setpoint pour voir si une oscillation vient du PID."
    ),
    'erpm': (
        "eRPM / VIBRATION MOTEUR\n\n"
        "Ce que c'est : fréquence de rotation moteur estimée depuis eRPM (abs(eRPM)/60 en Hz) et spectres eRPM.\n\n"
        "À regarder :\n"
        "- Les traces montrent l'évolution du régime moteur; un moteur qui décroche se voit.\n"
        "- Les spectres eRPM révèlent des modulations/vibrations liées au régime.\n"
        "- Si les colonnes eRPM sont absentes du log, l'onglet l'indique clairement.\n"
        "Astuce : comparez les pics spectraux gyro avec le régime moteur pour identifier une vibration moteur."
    ),
    'rc': (
        "RC (commandes)\n\n"
        "Ce que c'est : commandes RC brutes (roll/pitch/yaw/throttle) envoyées par la radio.\n\n"
        "À regarder :\n"
        "- Permet de corréler les mouvements demandés avec la réponse gyro/PID.\n"
        "- Pics/bruit sur RC = souci radio (à distinguer d'un souci PID).\n"
        "Astuce : utile avec la sélection temporelle pour isoler un moment précis du vol."
    ),
}


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title('PID / Filter Toolbox — Betaflight V1')
        self.geometry('1400x900')

        self.df = None
        self.analyse = {}
        self.flags = []
        self.recommandations = []
        self.tab_keys = [key for key, _ in TAB_LABELS]
        self.tabs: dict[str, ttk.Frame] = {}
        self.rendered_tabs: set[str] = set()
        self.tab_figures: dict[str, list] = {}
        self.tab_canvases: dict[str, tk.Canvas] = {}
        self.tab_scrollbars: dict[str, ttk.Scrollbar] = {}
        self.tab_inner_frames: dict[str, ttk.Frame] = {}
        self.tab_window_ids: dict[str, object] = {}
        self.selection: tuple[float, float] | None = None
        self.span_selectors: list[SpanSelector] = []

        # Barre supérieure
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side='top', fill='x')
        ttk.Button(top, text='Charger un .bbl', command=self._choisir_fichier).pack(side='left')
        self.file_label = ttk.Label(top, text='Aucun fichier')
        self.file_label.pack(side='left', padx=12)
        ttk.Button(top, text='?', width=3, command=self.show_help).pack(side='left', padx=(4, 8))
        self.selection_label = ttk.Label(top, text='Sélection : log entier')
        self.selection_label.pack(side='left', padx=8)
        ttk.Button(top, text='Réinitialiser sélection',
                   command=lambda: self.set_selection(None, None)).pack(side='left', padx=4)
        self.status_label = ttk.Label(top, text='Prêt')
        self.status_label.pack(side='right')

        # Zone principale : onglets à gauche, analyse / recommandations à droite
        main = ttk.Frame(self)
        main.pack(side='top', fill='both', expand=True)

        left = ttk.Frame(main)
        left.pack(side='left', fill='both', expand=True)
        self.notebook = ttk.Notebook(left)
        self.notebook.pack(side='top', fill='both', expand=True)
        for key, label in TAB_LABELS:
            frame = ttk.Frame(self.notebook)
            self.tabs[key] = frame
            self.notebook.add(frame, text=label)
            self.tab_figures[key] = []
        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

        right = ttk.Frame(main, width=420)
        right.pack(side='right', fill='y', padx=(8, 0))
        right.pack_propagate(False)

        tk.Label(right, text='Analyse', font=('TkDefaultFont', 10, 'bold')).pack(
            side='top', anchor='w', pady=(4, 2))
        self.analyse_text = tk.Text(right, wrap='word', height=12, state='disabled')
        self.analyse_text.pack(side='top', fill='both', expand=False)
        self._add_scrollbar(self.analyse_text)

        tk.Label(right, text='Flags', font=('TkDefaultFont', 10, 'bold')).pack(
            side='top', anchor='w', pady=(8, 2))
        self.flags_text = tk.Text(right, wrap='word', height=7, state='disabled')
        self.flags_text.pack(side='top', fill='both', expand=False)
        self._add_scrollbar(self.flags_text)

        tk.Label(right, text='Recommandations', font=('TkDefaultFont', 10, 'bold')).pack(
            side='top', anchor='w', pady=(8, 2))
        self.recommandations_text = tk.Text(right, wrap='word', height=10, state='disabled')
        self.recommandations_text.pack(side='top', fill='both', expand=True)
        self._add_scrollbar(self.recommandations_text)
        for tag in [f'lien_{key}' for key in self.tab_keys]:
            self.recommandations_text.tag_configure(tag, foreground='#065fd4', underline=True)
        self.recommandations_text.bind('<Button-1>', self._on_link_click)

        tk.Label(right, text='Sélection', font=('TkDefaultFont', 10, 'bold')).pack(
            side='top', anchor='w', pady=(8, 2))
        self.selection_text = tk.Text(right, wrap='word', height=10, state='disabled')
        self.selection_text.pack(side='top', fill='both', expand=False)
        self._add_scrollbar(self.selection_text)
        self._set_text(self.selection_text, 'Aucune sélection (glisser sur un graphe temporel).')

    @staticmethod
    def _add_scrollbar(text_widget: tk.Text) -> None:
        scroll = ttk.Scrollbar(text_widget.master, orient='vertical',
                               command=text_widget.yview)
        scroll.pack(side='right', fill='y')
        text_widget.config(yscrollcommand=scroll.set)

    def _choisir_fichier(self) -> None:
        path = filedialog.askopenfilename(
            title='Choisir un log Betaflight',
            filetypes=[('Blackbox .bbl', '*.bbl'), ('Tous les fichiers', '*.*')],
        )
        if path:
            self.load_file(path)

    def _on_tab_changed(self, _event=None) -> None:
        try:
            index = self.notebook.index(self.notebook.select())
        except (tk.TclError, ValueError):
            return
        if 0 <= index < len(self.tab_keys):
            self.show_plot(self.tab_keys[index])

    def _on_link_click(self, event) -> None:
        tags = self.recommandations_text.tag_names(f'@{event.x},{event.y}')
        for tag in tags:
            if tag.startswith('lien_'):
                key = tag[len('lien_'):]
                if key in self.tabs:
                    self.notebook.select(self.tabs[key])
                    self.show_plot(key)
                break

    def _current_tab_key(self) -> str:
        try:
            index = self.notebook.index(self.notebook.select())
        except (tk.TclError, ValueError):
            return self.tab_keys[0]
        if 0 <= index < len(self.tab_keys):
            return self.tab_keys[index]
        return self.tab_keys[0]

    def show_help(self) -> None:
        """Ouvre une aide contextuelle pour l'onglet courant (texte statique, hors ligne)."""
        key = self._current_tab_key()
        title = dict(TAB_LABELS).get(key, key)
        text = HELP_TEXT.get(key, "Aucune aide disponible pour cet onglet.")
        win = tk.Toplevel(self)
        win.title(f"Aide — {title}")
        win.geometry('700x420')
        frame = ttk.Frame(win, padding=8)
        frame.pack(fill='both', expand=True)
        txt = tk.Text(frame, wrap='word')
        txt.insert('1.0', text)
        txt.config(state='disabled')
        txt.pack(side='left', fill='both', expand=True)
        scroll = ttk.Scrollbar(frame, orient='vertical', command=txt.yview)
        scroll.pack(side='right', fill='y')
        txt.config(yscrollcommand=scroll.set)
        ttk.Button(win, text='Fermer', command=win.destroy).pack(side='bottom', pady=6)

    def _clear_plots(self) -> None:
        self.span_selectors = []
        for key in self.tab_keys:
            self.tab_window_ids.pop(key, None)
            for container_map in (self.tab_inner_frames, self.tab_canvases,
                                  self.tab_scrollbars):
                container = container_map.pop(key, None)
                if container is not None:
                    try:
                        container.destroy()
                    except (AttributeError, tk.TclError):
                        pass
            for widget in self.tabs[key].winfo_children():
                widget.destroy()
            for fig in self.tab_figures[key]:
                plt.close(fig)
            self.tab_figures[key] = []
        self.rendered_tabs.clear()

    def _set_text(self, widget: tk.Text, content: str) -> None:
        widget.config(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('1.0', content)
        widget.config(state='disabled')

    @staticmethod
    def _fmt(value, suffix: str = '') -> str:
        if value is None:
            return 'N/A'
        if isinstance(value, float):
            return f'{value:.2f}{suffix}'
        return f'{value}{suffix}'

    def _update_panels(self) -> None:
        a = self.analyse
        lines = [
            f"Échantillons : {self._fmt(a.get('n_samples'))}",
            f"Durée : {self._fmt(a.get('duration_s'), ' s')}",
            f"Fréquence d'échantillonnage : {self._fmt(a.get('sample_rate_hz'), ' Hz')}",
            '',
            'Flicks détectés :',
        ]
        for axe in ('roll', 'pitch'):
            lines.append(f"  {axe} : {a.get('flick_counts', {}).get(axe, 'N/A')}")
        lines.append('')
        lines.append('Ratio bruit / gyro (unfilt / filtré) :')
        for axe in ('roll', 'pitch', 'yaw'):
            lines.append(f"  {axe} : {self._fmt(a.get('noise_ratio', {}).get(axe))}")
        lines.append('')
        lines.append('Pic dominant (Hz / magnitude) :')
        for col in ('gyro_roll', 'gyro_pitch', 'gyro_yaw', 'd_roll', 'd_pitch'):
            freq = self._fmt(a.get('dominant_freq_hz', {}).get(col), ' Hz')
            mag = self._fmt(a.get('dominant_mag', {}).get(col))
            lines.append(f'  {col} : {freq} / {mag}')
        lines.append('')
        lines.append('Overshoot step response :')
        for axe in ('roll', 'pitch'):
            lines.append(f"  {axe} : {self._fmt(a.get('step_overshoot_pct', {}).get(axe), ' %')}")
        lines.append('')
        lines.append('Oscillation 5–80 Hz (band_ratio / pic) :')
        oscillation = a.get('oscillation') or {}
        for axe in ('roll', 'pitch'):
            entry = oscillation.get(axe) or {}
            ratio = self._fmt(entry.get('band_ratio'))
            freq = self._fmt(entry.get('peak_freq_hz'), ' Hz')
            lines.append(f'  {axe} : {ratio} / {freq}')
        self._set_text(self.analyse_text, '\n'.join(lines))

        flags = recommendation.detect_flags(self.analyse)
        flag_lines = []
        for flag in flags:
            flag_lines.append(
                f"[{flag['severity'].upper()}] {flag['title']} : "
                f"{self._fmt(flag.get('value'))}"
            )
        if not flag_lines:
            flag_lines.append('Aucun flag obvious détecté')
        self._set_text(self.flags_text, '\n'.join(flag_lines))

        rec_lines = []
        link_lines = []
        for item in self.recommandations:
            number = item.get('number')
            prefix = f'Recommandation {number} : ' if number is not None else ''
            rec_lines.append(f"{prefix}[{item['severity'].upper()}] {item['title']}")
            rec_lines.append(item['message'])
            plot = item.get('related_plot')
            if plot and plot in self.tabs:
                link_lines.append((len(rec_lines) + 1, plot))
                rec_lines.append(f'Voir la courbe : {plot}')
            rec_lines.append('')
        self._set_text(self.recommandations_text, '\n'.join(rec_lines))
        for line_no, plot in link_lines:
            self.recommandations_text.tag_add(
                f'lien_{plot}', f'{line_no}.0', f'{line_no}.end')

    def _format_selection(self, stats: dict) -> str:
        if not stats or stats.get('n_samples', 0) == 0:
            if stats and stats.get('t_min_s') is not None:
                return (
                    f"Fenêtre : {self._fmt(stats.get('t_min_s'), ' s')} -> "
                    f"{self._fmt(stats.get('t_max_s'), ' s')}\n"
                    f"Durée : {self._fmt(stats.get('duration_s'), ' s')}\n"
                    "Échantillons : 0\n(aucune donnée dans cette fenêtre)"
                )
            return 'Aucune sélection (glisser sur un graphe temporel).'
        lines = [
            f"Fenêtre : {self._fmt(stats.get('t_min_s'), ' s')} -> {self._fmt(stats.get('t_max_s'), ' s')}",
            f"Durée : {self._fmt(stats.get('duration_s'), ' s')}",
            f"Échantillons : {stats.get('n_samples', 0)}",
            '',
            'Par axe (gyro / setpoint) :',
        ]
        for axe, data in (stats.get('per_axis') or {}).items():
            lines.append(f'  [{axe}]')
            lines.append(
                f"    gyro min/max/mean : {self._fmt(data.get('gyro_min'))} / "
                f"{self._fmt(data.get('gyro_max'))} / {self._fmt(data.get('gyro_mean'))}"
            )
            lines.append(
                f"    gyro RMS / ptp : {self._fmt(data.get('gyro_rms'))} / {self._fmt(data.get('gyro_ptp'))}"
            )
            lines.append(
                f"    setpoint min/max/mean : {self._fmt(data.get('setpoint_min'))} / "
                f"{self._fmt(data.get('setpoint_max'))} / {self._fmt(data.get('setpoint_mean'))}"
            )
            lines.append(f"    tracking MAE |gyro-setpoint| : {self._fmt(data.get('tracking_mae'))}")
        motors = stats.get('motors') or {}
        if motors:
            lines.append('')
            lines.append('Motors (min/max/mean) :')
            for col, data in motors.items():
                lines.append(
                    f"  {col} : {self._fmt(data.get('min'))} / {self._fmt(data.get('max'))} / {self._fmt(data.get('mean'))}"
                )
        return '\n'.join(lines)

    def set_selection(self, t_min_s: float | None, t_max_s: float | None) -> None:
        """Met à jour la sélection temporelle et le panneau Sélection (sans muter df)."""
        if t_min_s is None or t_max_s is None or self.df is None:
            self.selection = None
            self.selection_label.config(text='Sélection : log entier')
            self._set_text(self.selection_text, 'Aucune sélection (glisser sur un graphe temporel).')
            return
        try:
            t0 = float(t_min_s)
            t1 = float(t_max_s)
        except (TypeError, ValueError):
            self.selection = None
            self.selection_label.config(text='Sélection : log entier')
            self._set_text(self.selection_text, 'Aucune sélection (glisser sur un graphe temporel).')
            return
        if t0 > t1:
            t0, t1 = t1, t0
        self.selection = (t0, t1)
        self.selection_label.config(text=f'Sélection : {t0:.3f} s -> {t1:.3f} s')
        stats = analysis.selection_stats(self.df, t0, t1)
        self._set_text(self.selection_text, self._format_selection(stats))

    def _figures_for_tab(self, key: str) -> list:
        df = self.df
        if key == 'gyro':
            figs = []
            for axe in ('roll', 'pitch', 'yaw'):
                unfilt = f'gyro_unfilt_{axe}'
                filt = f'gyro_{axe}'
                if unfilt in getattr(df, 'columns', []) and filt in getattr(df, 'columns', []):
                    figs.append(courbe.courbes_temporelle(df, 'gyro', unfilt, filt))
                elif filt in getattr(df, 'columns', []):
                    figs.append(courbe.courbes_temporelle(df, 'gyro', filt))
                elif unfilt in getattr(df, 'columns', []):
                    figs.append(courbe.courbes_temporelle(df, 'gyro', unfilt))
            return figs
        if key == 'spectra':
            return [
                courbe.courbe_spectre(df, 'gyro', 'gyro_roll'),
                courbe.courbe_spectre(df, 'gyro', 'gyro_pitch'),
                courbe.courbe_spectre(df, 'gyro', 'gyro_yaw'),
            ]
        if key == 'dterm':
            return [
                courbe.courbe_spectre(df, 'd-term', 'd_roll'),
                courbe.courbe_spectre(df, 'd-term', 'd_pitch'),
            ]
        if key == 'step':
            return [
                courbe.courbe_step_response(df, 'roll'),
                courbe.courbe_step_response(df, 'pitch'),
            ]
        if key == 'setpoint':
            return [
                courbe.courbe_setpoint_gyro(df, 'setpoint', 'roll'),
                courbe.courbe_setpoint_gyro(df, 'setpoint', 'pitch'),
                courbe.courbe_setpoint_gyro(df, 'setpoint', 'yaw'),
            ]
        if key == 'pidsum':
            figs = []
            for axe in ('roll', 'pitch', 'yaw'):
                figs.append(courbe.courbe_multi_lignes(
                    df, f'PID P/I - {axe}',
                    [f'p_{axe}', f'i_{axe}'],
                    labels=[f'P {axe}', f'I {axe}'],
                    ylabel='valeur',
                ))
                d_f_cols = [c for c in (f'd_{axe}', f'f_{axe}') if c in getattr(df, 'columns', [])]
                if d_f_cols:
                    figs.append(courbe.courbe_multi_lignes(
                        df, f'PID D/F - {axe}',
                        d_f_cols,
                        labels=[('D ' + axe) if c.startswith('d_') else ('F ' + axe) for c in d_f_cols],
                        ylabel='valeur',
                    ))
            return figs
        if key == 'motors':
            figs = [
                courbe.courbe_multi_lignes(
                    df, 'Motors', ['motor_0', 'motor_1', 'motor_2', 'motor_3'],
                    labels=['motor 0', 'motor 1', 'motor 2', 'motor 3'],
                    ylabel='valeur',
                ),
                courbe.courbe_multi_lignes(
                    df, 'Throttle', ['setpoint_throttle', 'rc_throttle'],
                    labels=['setpoint throttle', 'rc throttle'],
                    ylabel='valeur',
                ),
            ]
            return figs
        if key == 'erpm':
            figs = [courbe.courbe_erpm_vibration(df)]
            for col in ('rpm_0', 'rpm_1', 'rpm_2', 'rpm_3'):
                if col in getattr(df, 'columns', []):
                    figs.append(courbe.courbe_spectre(df, 'erpm', col))
            if len(figs) == 1:
                # no rpm columns found; keep the annotated figure only
                pass
            return figs
        if key == 'rc':
            return [
                courbe.courbe_multi_lignes(
                    df, 'RC commands',
                    ['rc_roll', 'rc_pitch', 'rc_yaw', 'rc_throttle'],
                    labels=['rc roll', 'rc pitch', 'rc yaw', 'rc throttle'],
                    ylabel='valeur',
                )
            ]
        return []

    def _update_scrollregion(self, tab_key: str) -> None:
        canvas = self.tab_canvases.get(tab_key)
        if canvas is None:
            return
        try:
            bbox = canvas.bbox('all')
            if bbox is None:
                bbox = (0, 0, canvas.winfo_width(), 0)
            canvas.configure(scrollregion=bbox)
        except tk.TclError:
            pass

    def _bind_scroll(self, widget, tab_key: str) -> None:
        """Molette (Windows/macOS/Linux) → défilement vertical du canvas de l'onglet."""
        def _wheel(event):
            step = -1 if event.delta > 0 else 1
            self.tab_canvases[tab_key].yview_scroll(step, 'units')

        def _up(_event):
            self.tab_canvases[tab_key].yview_scroll(-1, 'units')

        def _down(_event):
            self.tab_canvases[tab_key].yview_scroll(1, 'units')

        widget.bind('<MouseWheel>', _wheel)
        widget.bind('<Button-4>', _up)
        widget.bind('<Button-5>', _down)

    def _setup_scrollable_tab(self, tab_key: str) -> tuple[tk.Canvas, ttk.Frame]:
        """Crée canvas + barre verticale + frame interne pour un onglet."""
        parent = self.tabs[tab_key]
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor='nw')
        self.tab_canvases[tab_key] = canvas
        self.tab_scrollbars[tab_key] = scrollbar
        self.tab_inner_frames[tab_key] = inner
        self.tab_window_ids[tab_key] = window_id

        def _on_canvas_configure(event):
            try:
                canvas.itemconfigure(window_id, width=event.width)
            except tk.TclError:
                pass
            self._update_scrollregion(tab_key)

        inner.bind('<Configure>', lambda _event: self._update_scrollregion(tab_key))
        canvas.bind('<Configure>', _on_canvas_configure)
        self._bind_scroll(canvas, tab_key)
        self._bind_scroll(inner, tab_key)
        return canvas, inner

    def show_plot(self, tab_key: str) -> None:
        """Rendu paresseux des courbes d'un onglet sélectionné (défilable)."""
        if tab_key not in self.tabs or self.df is None or tab_key in self.rendered_tabs:
            return
        try:
            figures = self._figures_for_tab(tab_key)
            canvas, inner = self._setup_scrollable_tab(tab_key)
            for fig in figures:
                row = ttk.Frame(inner)
                row.pack(side='top', fill='both', expand=False, padx=4, pady=4)
                fig_canvas = FigureCanvasTkAgg(fig, master=row)
                fig_canvas.draw()
                fig_widget = fig_canvas.get_tk_widget()
                fig_widget.pack(side='top', fill='both', expand=False)
                toolbar = NavigationToolbar2Tk(fig_canvas, row)
                toolbar.pack(side='top', fill='x', expand=False)
                self._bind_scroll(fig_widget, tab_key)
                self._bind_scroll(toolbar, tab_key)
                if tab_key in TIME_DOMAIN_TABS:
                    for ax in fig.axes:
                        try:
                            selector = SpanSelector(
                                ax,
                                self._on_span_select,
                                direction='horizontal',
                                useblit=True,
                                interactive=False,
                                props=dict(alpha=0.2, facecolor='tab:blue'),
                            )
                            self.span_selectors.append(selector)
                        except Exception:
                            # Sélection non bloquante: l'affichage reste fonctionnel.
                            pass
            inner.update_idletasks()
            self._update_scrollregion(tab_key)
            self.tab_figures[tab_key] = figures
            self.rendered_tabs.add(tab_key)
            self.status_label.config(text=f'Courbes affichées : {tab_key}')
        except Exception as exc:
            self.status_label.config(text=f'Erreur d\'affichage ({tab_key}) : {exc}')

    def _on_span_select(self, xmin: float, xmax: float) -> None:
        """Callback SpanSelector: met à jour la sélection sans relancer l'analyse."""
        self.set_selection(xmin, xmax)

    def load_file(self, path: str) -> None:
        try:
            df = mise_en_dataframe(path, COLUMN)
            self.analyse = analysis.analyze(df)
            self.flags = recommendation.detect_flags(self.analyse)
            self.recommandations = recommendation.recommend(self.analyse)
            self.df = df
            self.selection = None
            self.file_label.config(text=os.path.basename(path))
            self._update_panels()
            self.set_selection(None, None)
            self._clear_plots()
            self.notebook.select(self.tabs['gyro'])
            self.show_plot('gyro')
            self.status_label.config(
                text=f'Chargé : {os.path.basename(path)} ({len(df)} échantillons)')
        except Exception as exc:
            self.flags = []
            self.recommandations = []
            self.analyse = {}
            self.df = None
            self.selection = None
            self._update_panels()
            self.set_selection(None, None)
            self.status_label.config(text=f'Erreur de chargement : {exc}')


def main() -> None:
    app = App()
    app.mainloop()
