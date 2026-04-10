# PID_Filter_drone

bbl-analyzer/
│
├── app/
│   │
│   ├── main.py                  # Point d'entrée — lance l'app Dash
│   │
│   ├── parser/
│   │   └── bbl_parser.py        # Lit le .bbl → DataFrame pandas  ← tu es ici
│   │
│   ├── analysis/
│   │   ├── pid_analysis.py      # Erreur gyro/setpoint, RMS, tracking
│   │   ├── fft_analysis.py      # FFT → détection fréquences d'oscillation
│   │   └── motor_analysis.py    # Saturation moteurs, bruit
│   │
│   ├── advisor/
│   │   └── pid_advisor.py       # Règles expertes → conseils texte
│   │
│   └── ui/
│       ├── layout.py            # Structure de la page Dash
│       └── charts.py            # Graphes Plotly (gyro vs setpoint, PID, etc.)
│
├── requirements.txt
└── README.md