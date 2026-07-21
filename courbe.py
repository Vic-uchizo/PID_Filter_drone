from bbl_parser import mise_en_dataframe, COLUMN
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import numpy as np
from scipy.fft import rfft, rfftfreq

chemin="fichier test/btfl_all_2.bbl"
df_donnees=mise_en_dataframe(chemin,COLUMN)


### Courbe pour filtrage ###
def courbes_temporelle(df_donnees,type,axe_y,axe_y_2=None):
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
    fig.savefig(f'courbe/temporelle/{type}/figure_{axe_y_2}.pdf') 
    return fig

def courbe_spectre(df_donnees,type,axe_y):
    t = df_donnees.loc[:, 'time_us'].values
    dt = np.median(np.diff(t)) * 1e-6  
    #fs = 1 / dt
    y = df_donnees.loc[:, axe_y].values
    y = y - np.mean(y)
    N = len(y)
    freqs = rfftfreq(N, d=dt)
    magnitude = np.abs(rfft(y)) / N
    fig, ax = plt.subplots()
    ax.plot(freqs, magnitude)
    ax.set_xlabel('Fréquence (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title(f'Spectre - {axe_y} filtré')
    ax.set_xlim(0, 500)
    #ax.set_ylim(0,4)
    ax.grid()
    fig.savefig(f'courbe/spectrale/{type}/figure_{axe_y}.pdf') 
    return fig

### Courbe pour step response ### A retravailler
def courbe_step_response(df_donnees, axe, seuil_derivee=500, avant_ms=50, apres_ms=300):
    t = df_donnees.loc[:, 'time_us'].values / 1e6
    dt = np.median(np.diff(t))
    sp = df_donnees.loc[:, f'setpoint_{axe}'].values
    gy = df_donnees.loc[:, f'gyro_{axe}'].values

    # detection des flicks (changements brusques de setpoint)
    derivee = np.gradient(sp, dt)
    indices_flick = np.where(np.abs(derivee) > seuil_derivee)[0]

    # eviter les detections trop rapprochees (garder un flick par evenement)
    ecart_min_index = int(0.1 / dt)  # 100 ms
    indices_filtres = []
    for idx in indices_flick:
        if not indices_filtres or idx - indices_filtres[-1] > ecart_min_index:
            indices_filtres.append(idx)

    n_avant = int(avant_ms / 1000 / dt)
    n_apres = int(apres_ms / 1000 / dt)
    taille_ref = n_avant + n_apres

    fig, ax = plt.subplots()
    toutes_sp, toutes_gy = [], []

    for idx in indices_filtres:
        debut = idx - n_avant
        fin = idx + n_apres
        if debut < 0 or fin > len(df_donnees):
            continue

        amplitude = np.max(np.abs(sp[debut:fin]))
        if amplitude < 1e-3:
            continue

        sp_norm = sp[debut:fin] / amplitude
        gy_norm = gy[debut:fin] / amplitude
        t_fenetre = t[debut:fin] - t[idx]

        ax.plot(t_fenetre, gy_norm, color='gray', alpha=0.2, linewidth=0.8)

        if len(sp_norm) == taille_ref:
            toutes_sp.append(sp_norm)
            toutes_gy.append(gy_norm)
            t_ref = t_fenetre

    if toutes_sp:
        sp_moyen = np.mean(toutes_sp, axis=0)
        gy_moyen = np.mean(toutes_gy, axis=0)
        ax.plot(t_ref, sp_moyen, label='setpoint', color='black', linestyle='--', linewidth=2)
        ax.plot(t_ref, gy_moyen, label='gyro (moyenne)', color='red', linewidth=2)

    ax.set_xlabel('temps (s)')
    ax.set_ylabel('amplitude normalisée')
    ax.set_title(f'Step response - {axe} ({len(toutes_sp)} flicks)')
    ax.legend()
    ax.grid()
    fig.savefig(f'courbe/step_response/figure_{axe}.pdf')
    return fig


def courbe_setpoint_gyro(df,type,axe):
    x=df_donnees.loc[:,'time_us']/1e6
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
    fig.savefig(f'courbe/temporelle/{type}/figure_setpoint_{axe}.pdf') 

    return fig

def stocker_courbes_filtre():
    fig_gyro_roll=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_roll','gyro_roll')
    fig_gyro_pitch=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_pitch','gyro_pitch')
    fig_gyro_yaw=courbes_temporelle(df_donnees,'gyro','gyro_unfilt_yaw','gyro_yaw')
    fig_gyro_roll_spectre=courbe_spectre(df_donnees,'gyro','gyro_roll')
    fig_gyro_pitch_spectre=courbe_spectre(df_donnees,'gyro','gyro_pitch')
    fig_gyro_yaw_spectre=courbe_spectre(df_donnees,'gyro','gyro_yaw')
    fig_d_term_roll_spectre=courbe_spectre(df_donnees,'d-term','d_roll')
    fig_d_term_pitch_spectre=courbe_spectre(df_donnees,'d-term','d_pitch')


    return (fig_gyro_roll,fig_gyro_pitch,fig_gyro_yaw,
            fig_gyro_roll_spectre,fig_gyro_pitch_spectre,fig_gyro_yaw_spectre,
            fig_d_term_roll_spectre, fig_d_term_pitch_spectre)


def stocker_courbes_pid():
    fig_step_roll=courbe_step_response(df_donnees,'roll')
    fig_step_pitch=courbe_step_response(df_donnees,'pitch')
    fig_set_vs_gyro_roll=courbe_setpoint_gyro(df_donnees,'setpoint','roll')

    return(fig_step_roll,fig_step_pitch,
           fig_set_vs_gyro_roll)


if __name__=='__main__':
    
    (fig_gyro_roll,fig_gyro_pitch,fig_gyro_yaw,
    fig_gyro_roll_spectre,fig_gyro_pitch_spectre,fig_gyro_yaw_spectre,
    fig_d_term_roll_spectre, fig_d_term_pitch_spectre)=stocker_courbes_filtre()

    (fig_step_roll,fig_step_pitch,
           fig_set_vs_gyro_roll)=stocker_courbes_pid()

     # Ferme toutes les figures générées sauf celle à afficher
    for fig in (fig_gyro_roll, fig_gyro_pitch, fig_gyro_yaw,
                fig_gyro_roll_spectre, fig_gyro_pitch_spectre, fig_gyro_yaw_spectre,
                fig_d_term_roll_spectre, fig_d_term_pitch_spectre,
                fig_step_roll, fig_step_pitch):
        plt.close(fig)

    fig_set_vs_gyro_roll.show()
    plt.show()
    
