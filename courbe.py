from bbl_parser import mise_en_dataframe, COLUMN
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq


### Helpers purs partagés avec l'analyse ###
def detect_flicks(df, axe, seuil_derivee=500) -> np.ndarray:
    """Indices des flicks (variations brusques du setpoint), max 1 par 100 ms."""
    if (df is None or len(df) < 2 or 'time_us' not in df.columns
            or f'setpoint_{axe}' not in df.columns):
        return np.array([], dtype=int)
    t = np.asarray(df.loc[:, 'time_us'].values, dtype=float) / 1e6
    dt = np.median(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return np.array([], dtype=int)
    sp = np.asarray(df.loc[:, f'setpoint_{axe}'].values, dtype=float)

    # detection des flicks (changements brusques de setpoint)
    derivee = np.gradient(sp, dt)
    indices_flick = np.where(np.abs(derivee) > seuil_derivee)[0]

    # eviter les detections trop rapprochees (garder un flick par evenement)
    ecart_min_index = int(0.1 / dt)  # 100 ms
    indices_filtres = []
    for idx in indices_flick:
        if not indices_filtres or idx - indices_filtres[-1] > ecart_min_index:
            indices_filtres.append(idx)
    return np.array(indices_filtres, dtype=int)


def compute_spectrum(df, axe) -> tuple[np.ndarray, np.ndarray]:
    """Spectre (freqs, magnitude) du signal axe centré, avec dt issu de time_us."""
    if (df is None or len(df) < 2 or 'time_us' not in df.columns
            or axe not in df.columns):
        return np.array([]), np.array([])
    t = np.asarray(df.loc[:, 'time_us'].values, dtype=float)
    dt = np.median(np.diff(t)) * 1e-6
    if not np.isfinite(dt) or dt <= 0:
        return np.array([]), np.array([])
    y = np.asarray(df.loc[:, axe].values, dtype=float)
    y = y - np.mean(y)
    N = len(y)
    freqs = rfftfreq(N, d=dt)
    magnitude = np.abs(rfft(y)) / N
    return freqs, magnitude


def _step_windows(df, axe, seuil_derivee=500, avant_ms=50, apres_ms=300):
    """Fenêtres normalisées autour de chaque flick valide."""
    t = np.asarray(df.loc[:, 'time_us'].values, dtype=float) / 1e6
    sp = np.asarray(df.loc[:, f'setpoint_{axe}'].values, dtype=float)
    gy = np.asarray(df.loc[:, f'gyro_{axe}'].values, dtype=float)
    indices_filtres = detect_flicks(df, axe, seuil_derivee)
    dt = np.median(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return

    n_avant = int(avant_ms / 1000 / dt)
    n_apres = int(apres_ms / 1000 / dt)
    taille_ref = n_avant + n_apres

    for idx in indices_filtres:
        debut = idx - n_avant
        fin = idx + n_apres
        if debut < 0 or fin > len(df):
            continue

        amplitude = np.max(np.abs(sp[debut:fin]))
        if amplitude < 1e-3:
            continue

        sp_norm = sp[debut:fin] / amplitude
        gy_norm = gy[debut:fin] / amplitude
        t_fenetre = t[debut:fin] - t[idx]
        yield t_fenetre, sp_norm, gy_norm, len(sp_norm) == taille_ref


def step_response_average(df, axe, seuil_derivee=500, avant_ms=50, apres_ms=300) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Moyenne des réponses à chaque flick: (t_ref, sp_moyen, gy_moyen, n_flicks)."""
    if (df is None or len(df) < 2 or 'time_us' not in df.columns
            or f'setpoint_{axe}' not in df.columns
            or f'gyro_{axe}' not in df.columns):
        return None
    toutes_sp, toutes_gy, t_ref = [], [], None
    for t_fenetre, sp_norm, gy_norm, complete in _step_windows(
            df, axe, seuil_derivee, avant_ms, apres_ms):
        if complete:
            toutes_sp.append(sp_norm)
            toutes_gy.append(gy_norm)
            t_ref = t_fenetre

    if not toutes_sp:
        return None

    sp_moyen = np.mean(toutes_sp, axis=0)
    gy_moyen = np.mean(toutes_gy, axis=0)
    return t_ref, sp_moyen, gy_moyen, len(toutes_sp)


### Courbe pour filtrage ###
def courbes_temporelle(df_donnees, type, axe_y, axe_y_2=None, save_path: str | None = None):
    x=df_donnees.loc[:,'time_us']/1e6
    y1=df_donnees.loc[:,axe_y]
    fig,ax=plt.subplots()
    ax.plot(x,y1,label=axe_y)
    if axe_y_2 is not None :
        y2=df_donnees.loc[:,axe_y_2]
        ax.plot(x,y2,label=axe_y_2)

    ax.set_xlabel('temps en secondes')
    ax.set_ylabel('y')
    ax.set_title(type)
    ax.legend()
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)
    return fig

def courbe_spectre(df_donnees,type,axe_y, save_path: str | None = None):
    freqs, magnitude = compute_spectrum(df_donnees, axe_y)
    fig, ax = plt.subplots()
    ax.plot(freqs, magnitude)
    ax.set_xlabel('Fréquence (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title(f'Spectre - {axe_y} filtré')
    ax.set_xlim(0, 500)
    #ax.set_ylim(0,4)
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)
    return fig

### Courbe pour step response ### A retravailler
def courbe_step_response(df_donnees, axe, seuil_derivee=500, avant_ms=50, apres_ms=300, save_path: str | None = None):
    fig, ax = plt.subplots()
    for t_fenetre, sp_norm, gy_norm, _ in _step_windows(
            df_donnees, axe, seuil_derivee, avant_ms, apres_ms):
        ax.plot(t_fenetre, gy_norm, color='gray', alpha=0.2, linewidth=0.8)

    result = step_response_average(df_donnees, axe, seuil_derivee, avant_ms, apres_ms)
    if result is not None:
        t_ref, sp_moyen, gy_moyen, n_flicks = result
        ax.plot(t_ref, sp_moyen, label='setpoint', color='black', linestyle='--', linewidth=2)
        ax.plot(t_ref, gy_moyen, label='gyro (moyenne)', color='red', linewidth=2)
    else:
        n_flicks = 0

    ax.set_xlabel('temps (s)')
    ax.set_ylabel('amplitude normalisée')
    ax.set_title(f'Step response - {axe} ({n_flicks} flicks)')
    ax.legend()
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)
    return fig


def courbe_setpoint_gyro(df,type,axe, save_path: str | None = None):
    x=df.loc[:,'time_us']/1e6
    y1=df.loc[:,f'gyro_{axe}']
    y2=df.loc[:,f'setpoint_{axe}']
    fig,ax=plt.subplots()
    ax.plot(x,y1,label=f'gyro {axe}')
    ax.plot(x,y2,label=f'Setpoint {axe}')
    ax.set_xlabel('temps en secondes')
    ax.set_ylabel('y')
    ax.set_title(type)
    ax.legend()
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)

    return fig


def courbe_multi_lignes(df, title, columns, labels=None, save_path: str | None = None,
                        xlabel='temps en secondes', ylabel='y') -> matplotlib.figure.Figure:
    """Trace les colonnes présentes en fonction du temps. Ignore les colonnes absentes.
    Si aucune colonne n'est présente, retourne une figure vide annotée."""
    fig, ax = plt.subplots()
    if df is None or 'time_us' not in getattr(df, 'columns', []):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(0.5, 0.5, 'données absentes', ha='center', va='center',
                transform=ax.transAxes)
        ax.grid()
        if save_path is not None:
            fig.savefig(save_path)
        return fig
    x = pd.to_numeric(df['time_us'], errors='coerce').to_numpy(dtype=float) / 1e6
    plotted = 0
    for i, col in enumerate(columns):
        if col not in df.columns:
            continue
        y = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)
        label = labels[i] if labels is not None and i < len(labels) else col
        ax.plot(x, y, label=label)
        plotted += 1
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if plotted > 0:
        ax.legend()
    else:
        ax.text(0.5, 0.5, 'données absentes', ha='center', va='center',
                transform=ax.transAxes)
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)
    return fig


def courbe_erpm_vibration(df, save_path: str | None = None) -> matplotlib.figure.Figure:
    """Fréquence moteur (Hz) estimée depuis eRPM (abs(eRPM)/60) en fonction du temps.
    Si aucune colonne eRPM n'est disponible, retourne une figure annotée."""
    rpm_cols = [f'rpm_{i}' for i in range(4)]
    fig, ax = plt.subplots()
    if df is None or 'time_us' not in getattr(df, 'columns', []):
        ax.set_title('Vibration moteur (eRPM)')
        ax.set_xlabel('temps en secondes')
        ax.set_ylabel('Fréquence (Hz)')
        ax.text(0.5, 0.5, 'données eRPM absentes', ha='center', va='center',
                transform=ax.transAxes)
        ax.grid()
        if save_path is not None:
            fig.savefig(save_path)
        return fig
    x = pd.to_numeric(df['time_us'], errors='coerce').to_numpy(dtype=float) / 1e6
    plotted = 0
    for col in rpm_cols:
        if col not in df.columns:
            continue
        y = np.abs(pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)) / 60.0
        ax.plot(x, y, label=col)
        plotted += 1
    ax.set_xlabel('temps en secondes')
    ax.set_ylabel('Fréquence (Hz)')
    ax.set_title('Vibration moteur (eRPM)')
    if plotted > 0:
        ax.legend()
    else:
        ax.text(0.5, 0.5, 'données eRPM absentes', ha='center', va='center',
                transform=ax.transAxes)
    ax.grid()
    if save_path is not None:
        fig.savefig(save_path)
    return fig

def stocker_courbes_filtre(df_donnees):
    fig_gyro_roll=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_roll','gyro_roll', f'courbe/temporelle/gyro/figure_gyro_roll.pdf')
    fig_gyro_pitch=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_pitch','gyro_pitch', f'courbe/temporelle/gyro/figure_gyro_pitch.pdf')
    fig_gyro_yaw=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_yaw','gyro_yaw', f'courbe/temporelle/gyro/figure_gyro_yaw.pdf')
    fig_gyro_roll_spectre=courbe_spectre(df_donnees,'gyro','gyro_roll', f'courbe/spectrale/gyro/figure_gyro_roll.pdf')
    fig_gyro_pitch_spectre=courbe_spectre(df_donnees,'gyro','gyro_pitch', f'courbe/spectrale/gyro/figure_gyro_pitch.pdf')
    fig_gyro_yaw_spectre=courbe_spectre(df_donnees,'gyro','gyro_yaw', f'courbe/spectrale/gyro/figure_gyro_yaw.pdf')
    fig_d_term_roll_spectre=courbe_spectre(df_donnees,'d-term','d_roll', f'courbe/spectrale/d-term/figure_d_roll.pdf')
    fig_d_term_pitch_spectre=courbe_spectre(df_donnees,'d-term','d_pitch', f'courbe/spectrale/d-term/figure_d_pitch.pdf')


    return (fig_gyro_roll,fig_gyro_pitch,fig_gyro_yaw,
            fig_gyro_roll_spectre,fig_gyro_pitch_spectre,fig_gyro_yaw_spectre,
            fig_d_term_roll_spectre, fig_d_term_pitch_spectre)


def stocker_courbes_pid(df_donnees):
    fig_step_roll=courbe_step_response(df_donnees,'roll', save_path='courbe/step_response/figure_roll.pdf')
    fig_step_pitch=courbe_step_response(df_donnees,'pitch', save_path='courbe/step_response/figure_pitch.pdf')
    fig_set_vs_gyro_roll=courbe_setpoint_gyro(df_donnees,'setpoint','roll', save_path='courbe/temporelle/setpoint/figure_setpoint_roll.pdf')

    return(fig_step_roll,fig_step_pitch,
           fig_set_vs_gyro_roll)


if __name__=='__main__':
    chemin="fichier test/btfl_all_2.bbl"
    df_donnees=mise_en_dataframe(chemin,COLUMN)

    (fig_gyro_roll,fig_gyro_pitch,fig_gyro_yaw,
    fig_gyro_roll_spectre,fig_gyro_pitch_spectre,fig_gyro_yaw_spectre,
    fig_d_term_roll_spectre, fig_d_term_pitch_spectre)=stocker_courbes_filtre(df_donnees)

    (fig_step_roll,fig_step_pitch,
           fig_set_vs_gyro_roll)=stocker_courbes_pid(df_donnees)

     # Ferme toutes les figures générées sauf celle à afficher
    for fig in (fig_gyro_roll, fig_gyro_pitch, fig_gyro_yaw,
                fig_gyro_roll_spectre, fig_gyro_pitch_spectre, fig_gyro_yaw_spectre,
                fig_d_term_roll_spectre, fig_d_term_pitch_spectre,
                fig_step_roll, fig_step_pitch):
        plt.close(fig)

    fig_set_vs_gyro_roll.show()
    plt.show()
