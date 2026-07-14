import pandas as pd
from orangebox import Parser
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq

#The goal is to rename the variable to call them easier
COLUMN = {
    "time": "time_us",

    # Gyro 
    "gyroADC[0]": "gyro_roll",
    "gyroADC[1]": "gyro_pitch",
    "gyroADC[2]": "gyro_yaw",
    "gyroUnfilt[0]": "gyro_unfilt_roll",
    "gyroUnfilt[1]": "gyro_unfilt_pitch",
    "gyroUnfilt[2]": "gyro_unfilt_yaw",

    # Setpoint
    "setpoint[0]": "setpoint_roll",
    "setpoint[1]": "setpoint_pitch",
    "setpoint[2]": "setpoint_yaw",
    "setpoint[3]": "setpoint_throttle",

    # RC Command
    "rcCommand[0]": "rc_roll",
    "rcCommand[1]": "rc_pitch",
    "rcCommand[2]": "rc_yaw",
    "rcCommand[3]": "rc_throttle",

    # PID term
    "axisP[0]": "p_roll",
    "axisP[1]": "p_pitch",
    "axisP[2]": "p_yaw",
    "axisI[0]": "i_roll",
    "axisI[1]": "i_pitch",
    "axisI[2]": "i_yaw",
    "axisD[0]": "d_roll",
    "axisD[1]": "d_pitch",
    "axisF[0]": "f_roll",
    "axisF[1]": "f_pitch",
    "axisF[2]": "f_yaw", #feedforward

    # Moteurs
    "motor[0]": "motor_0",
    "motor[1]": "motor_1",
    "motor[2]": "motor_2",
    "motor[3]": "motor_3",

    # RPM
    "eRPM[0]": "rpm_0",
    "eRPM[1]": "rpm_1",
    "eRPM[2]": "rpm_2",
    "eRPM[3]": "rpm_3",

    # Batterie
    "vbatLatest": "vbat",

}

#getting the data
def mise_en_dataframe(chemin,COLUMN) :
    parser=Parser.load(chemin)
    headers     = parser.headers      
    field_names = parser.field_names  
    #print(field_names)  
    log_count   = parser.reader.log_count  

    frame_list=[]
    for frame in parser.frames():
        frame_list.append(frame.data)
    df_donnees=pd.DataFrame(frame_list, columns=field_names)
    df_donnees.rename(columns=COLUMN, inplace=True)
    return df_donnees



if __name__=="__main__":
    df_donnees=mise_en_dataframe("fichier test/btfl_all_2.bbl",COLUMN) 
    y1=df_donnees.loc[:,'gyro_unfilt_roll']
    y2=df_donnees.loc[:,'gyro_roll']
    x=df_donnees.loc[:,'loopIteration']
    fig,ax=plt.subplots()
    ax.plot(x,y1,label='gyro non filtre')
    ax.plot(x,y2,label='gyro filtre')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Gyro')
    ax.legend()
    ax.grid()
    fig.savefig('figure_test.pdf') 

    ##Spectogramme
    t = df_donnees.loc[:, 'time_us'].values
    dt = np.median(np.diff(t)) * 1e-6  
    fs = 1 / dt
    y = df_donnees.loc[:, 'gyro_roll'].values
    y = y - np.mean(y)

    N = len(y)
    freqs = rfftfreq(N, d=dt)
    magnitude = np.abs(rfft(y)) / N

    fig2, ax2 = plt.subplots()
    ax2.plot(freqs, magnitude)
    ax2.set_xlabel('Fréquence (Hz)')
    ax2.set_ylabel('Magnitude')
    ax2.set_title('Spectre - gyro roll filtré')
    ax2.set_xlim(0, 500)
    ax2.grid()
    plt.show()