import matplotlib
matplotlib.use('TkAgg')

import os
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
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
)


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title('PID / Filter Toolbox — Betaflight V1')
        self.geometry('1400x900')

        self.df = None
        self.analyse = {}
        self.recommandations = []
        self.tab_keys = [key for key, _ in TAB_LABELS]
        self.tabs: dict[str, ttk.Frame] = {}
        self.rendered_tabs: set[str] = set()
        self.tab_figures: dict[str, list] = {}

        # Barre supérieure
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side='top', fill='x')
        ttk.Button(top, text='Charger un .bbl', command=self._choisir_fichier).pack(side='left')
        self.file_label = ttk.Label(top, text='Aucun fichier')
        self.file_label.pack(side='left', padx=12)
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
        self.analyse_text = tk.Text(right, wrap='word', height=18, state='disabled')
        self.analyse_text.pack(side='top', fill='both', expand=False)
        self._add_scrollbar(self.analyse_text)

        tk.Label(right, text='Recommandations', font=('TkDefaultFont', 10, 'bold')).pack(
            side='top', anchor='w', pady=(10, 2))
        self.recommandations_text = tk.Text(right, wrap='word', state='disabled')
        self.recommandations_text.pack(side='top', fill='both', expand=True)
        self._add_scrollbar(self.recommandations_text)
        for tag in [f'lien_{key}' for key in self.tab_keys]:
            self.recommandations_text.tag_configure(tag, foreground='#065fd4', underline=True)
        self.recommandations_text.bind('<Button-1>', self._on_link_click)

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

    def _clear_plots(self) -> None:
        for key in self.tab_keys:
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
        self._set_text(self.analyse_text, '\n'.join(lines))

        rec_lines = []
        link_lines = []
        for item in self.recommandations:
            rec_lines.append(f"[{item['severity'].upper()}] {item['title']}")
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

    def _figures_for_tab(self, key: str) -> list:
        df = self.df
        if key == 'gyro':
            return [
                courbe.courbes_temporelle(df, 'gyro', 'gyro_unfilt_roll', 'gyro_roll'),
                courbe.courbes_temporelle(df, 'gyro', 'gyro_unfilt_pitch', 'gyro_pitch'),
                courbe.courbes_temporelle(df, 'gyro', 'gyro_unfilt_yaw', 'gyro_yaw'),
            ]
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
            return [courbe.courbe_setpoint_gyro(df, 'setpoint', 'roll')]
        return []

    def show_plot(self, tab_key: str) -> None:
        """Rendu paresseux des courbes d'un onglet sélectionné."""
        if tab_key not in self.tabs or self.df is None or tab_key in self.rendered_tabs:
            return
        try:
            figures = self._figures_for_tab(tab_key)
            container = ttk.Frame(self.tabs[tab_key])
            container.pack(side='top', fill='both', expand=True)
            for fig in figures:
                row = ttk.Frame(container)
                row.pack(side='top', fill='both', expand=True)
                canvas = FigureCanvasTkAgg(fig, master=row)
                canvas.draw()
                canvas.get_tk_widget().pack(side='top', fill='both', expand=True)
                NavigationToolbar2Tk(canvas, row).pack(side='top', fill='x')
            self.tab_figures[tab_key] = figures
            self.rendered_tabs.add(tab_key)
            self.status_label.config(text=f'Courbes affichées : {tab_key}')
        except Exception as exc:
            self.status_label.config(text=f'Erreur d\'affichage ({tab_key}) : {exc}')

    def load_file(self, path: str) -> None:
        try:
            df = mise_en_dataframe(path, COLUMN)
            self.analyse = analysis.analyze(df)
            self.recommandations = recommendation.recommend(self.analyse)
            self.df = df
            self.file_label.config(text=os.path.basename(path))
            self._update_panels()
            self._clear_plots()
            self.notebook.select(self.tabs['gyro'])
            self.show_plot('gyro')
            self.status_label.config(
                text=f'Chargé : {os.path.basename(path)} ({len(df)} échantillons)')
        except Exception as exc:
            self.status_label.config(text=f'Erreur de chargement : {exc}')


def main() -> None:
    app = App()
    app.mainloop()
