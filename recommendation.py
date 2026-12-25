"""Règles déterministes et prudentes de conseils filtre / PID (V1)."""

import math

AXES = ('roll', 'pitch', 'yaw')
STEP_AXES = ('roll', 'pitch')
TAB_NAMES = {
    'gyro': 'gyro',
    'spectra': 'spectra',
    'dterm': 'dterm',
    'step': 'step',
    'setpoint': 'setpoint',
}


def _get(mapping, key):
    """Renvoie la valeur numérique si présente et finie, sinon None."""
    if not isinstance(mapping, dict):
        return None
    value = mapping.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _item(topic, severity, title, message, related_plot=None):
    return {
        'topic': topic,
        'severity': severity,
        'title': title,
        'message': message,
        'related_plot': TAB_NAMES.get(related_plot) if related_plot else None,
    }


def recommend(analysis: dict) -> list[dict]:
    """Deterministic, cautious rules. No I/O, no plotting, no randomness.

    Each item: {"topic": "filter"|"pid"|"data",
                "severity": "info"|"warn",
                "title": str,
                "message": str,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
    Messages are in French to match the project.
    """
    if not isinstance(analysis, dict):
        analysis = {}

    output: list[dict] = []

    # 1. Qualité / durée du log
    duration = _get(analysis, 'duration_s')
    sample_rate = _get(analysis, 'sample_rate_hz')
    n_samples = analysis.get('n_samples')
    try:
        too_short = (duration is None or sample_rate is None
                     or n_samples is None or int(n_samples) < 100)
    except (TypeError, ValueError):
        too_short = True
    if too_short:
        output.append(_item(
            'data', 'info', 'Log trop court',
            "Log trop court : FFT / step response non fiables, enregistrer un vol plus long",
        ))

    # 2. Présence de flicks
    flick_counts = analysis.get('flick_counts')
    if isinstance(flick_counts, dict):
        roll = flick_counts.get('roll') or 0
        pitch = flick_counts.get('pitch') or 0
    else:
        roll, pitch = 0, 0
    if roll + pitch == 0:
        output.append(_item(
            'data', 'info', 'Aucun flick détecté',
            "Aucun flick détecté : faire un test de flick pour activer l'analyse step response",
            'step',
        ))

    # 3. Filtrage gyro trop fort
    noise_ratio = analysis.get('noise_ratio')
    for axe in AXES:
        ratio = _get(noise_ratio, axe)
        if ratio is None or ratio <= 3.0:
            continue
        output.append(_item(
            'filter', 'warn', f'Filtrage gyro fort sur {axe}',
            f"Filtrage gyro fort sur {axe} (ratio {ratio:.2f}) : excès de délai possible, "
            "réduire le bruit à la source / revoir le lowpass prudemment",
            'gyro',
        ))

    # 4. Pics vibratoires au-dessus de 150 Hz
    dominant_freq = analysis.get('dominant_freq_hz')
    for axe in AXES:
        f_gyro = _get(dominant_freq, f'gyro_{axe}')
        f_d = _get(dominant_freq, f'd_{axe}')
        candidates = [(f, 'spectra') for f in (f_gyro,) if f is not None]
        candidates += [(f, 'dterm') for f in (f_d,) if f is not None]
        candidates = [(f, plot) for f, plot in candidates if f > 150]
        if not candidates:
            continue
        freq, plot = max(candidates, key=lambda pair: pair[0])
        output.append(_item(
            'filter', 'warn', f'Pic vibratoire sur {axe}',
            f"Pic vibratoire à {freq:.1f} Hz : envisager un notch / lowpass adapté, "
            "vérifier `spectra` / `dterm`",
            plot,
        ))

    # 5. Overshoot de la step response
    overshoot = analysis.get('step_overshoot_pct')
    for axe in STEP_AXES:
        value = _get(overshoot, axe)
        if value is None or value <= 20:
            continue
        output.append(_item(
            'pid', 'warn', f'Overshoot sur {axe}',
            f"Overshoot {value:.1f}% sur {axe} : revoir P/D progressivement, "
            "vérifier le filtre D, ouvrir `step`",
            'step',
        ))

    # 6. Rappel de prudence (toujours en dernier)
    output.append(_item(
        'data', 'info', 'Rappel de prudence',
        "Rappel : changer un seul réglage à la fois, re-logger et comparer ; "
        "conseils à valider en vol",
    ))

    return output
