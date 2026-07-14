from bbl_parser import mise_en_dataframe, COLUMN
import matplotlib.pyplot as plt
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

if __name__=='__main__':
    (fig_gyro_roll,fig_gyro_pitch,fig_gyro_yaw,
    fig_gyro_roll_spectre,fig_gyro_pitch_spectre,fig_gyro_yaw_spectre,
    fig_d_term_roll_spectre, fig_d_term_pitch_spectre)=stocker_courbes_filtre()
    #plt.show()