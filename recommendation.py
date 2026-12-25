"""Flags d'anomalies et règles déterministes de conseils filtre / PID (V1)."""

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
REMINDER_MESSAGE = (
    "Rappel : changer un seul réglage à la fois, re-logger et comparer ; "
    "conseils à valider en vol"
)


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


def _oscillation_value(analysis, axe, key):
    """Renvoie une métrique d'oscillation pour un axe, ou None."""
    if not isinstance(analysis, dict):
        return None
    oscillation = analysis.get('oscillation')
    if not isinstance(oscillation, dict):
        return None
    entry = oscillation.get(axe)
    if not isinstance(entry, dict):
        return None
    return _get(entry, key)


def _flag(flag, topic, severity, title, metric, value, related_plot=None):
    return {
        'flag': flag,
        'topic': topic,
        'severity': severity,
        'title': title,
        'metric': metric,
        'value': value,
        'related_plot': TAB_NAMES.get(related_plot) if related_plot else None,
    }


def _rec_item(number, flag, topic, severity, title, message, related_plot=None):
    return {
        'number': number,
        'flag': flag,
        'topic': topic,
        'severity': severity,
        'title': title,
        'message': message,
        'related_plot': TAB_NAMES.get(related_plot) if related_plot else None,
    }


def detect_flags(analysis: dict) -> list[dict]:
    """Obvious problem flags detected from analysis metrics, in fixed order.

    Each item: {"flag": str, "topic": "filter"|"pid"|"data",
                "severity": "info"|"warn", "title": str,
                "metric": str, "value": float|int|None,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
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
        output.append(_flag(
            'SHORT_LOG', 'data', 'info', 'Log trop court',
            'duration_s', duration,
        ))

    # 2. Présence de flicks
    flick_counts = analysis.get('flick_counts')
    if isinstance(flick_counts, dict):
        roll = flick_counts.get('roll') or 0
        pitch = flick_counts.get('pitch') or 0
    else:
        roll, pitch = 0, 0
    if roll + pitch == 0:
        output.append(_flag(
            'NO_FLICKS', 'data', 'info', 'Aucun flick détecté',
            'flick_counts', int(roll + pitch), 'step',
        ))

    # 3. Overshoot de la step response
    overshoot = analysis.get('step_overshoot_pct')
    for axe in STEP_AXES:
        value = _get(overshoot, axe)
        if value is None or value <= 20:
            continue
        output.append(_flag(
            f'OVERSHOOT_{axe.upper()}', 'pid', 'warn',
            f'Overshoot sur {axe}', 'step_overshoot_pct', value, 'step',
        ))

    # 4. Oscillation 5-80 Hz sur le gyro filtré
    for axe in STEP_AXES:
        ratio = _oscillation_value(analysis, axe, 'band_ratio')
        if ratio is None or ratio <= 0.50:
            continue
        output.append(_flag(
            f'OSCILLATION_{axe.upper()}', 'pid', 'warn',
            f'Oscillation 5–80 Hz sur {axe}', 'band_ratio', ratio, 'setpoint',
        ))

    # 5. Filtrage gyro trop fort
    noise_ratio = analysis.get('noise_ratio')
    for axe in AXES:
        ratio = _get(noise_ratio, axe)
        if ratio is None or ratio <= 3.0:
            continue
        output.append(_flag(
            f'GYRO_FILTER_HIGH_{axe.upper()}', 'filter', 'warn',
            f'Filtrage gyro fort sur {axe}', 'noise_ratio', ratio, 'gyro',
        ))

    # 6. Pics vibratoires au-dessus de 150 Hz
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
        output.append(_flag(
            f'VIBRATION_PEAK_{axe.upper()}', 'filter', 'warn',
            f'Pic vibratoire sur {axe}', 'dominant_freq_hz', freq, plot,
        ))

    return output


def _message_for_flag(flag: dict, analysis: dict) -> str:
    """Conseil automatique en français associé à un flag détecté."""
    code = flag['flag']
    value = flag['value']

    if code == 'SHORT_LOG':
        return ("Log trop court : FFT / step response non fiables, "
                "enregistrer un vol plus long")
    if code == 'NO_FLICKS':
        return ("Aucun flick détecté : faire un test de flick pour "
                "activer l'analyse step response")

    axe = code.split('_')[-1].lower()
    if code.startswith('OVERSHOOT_'):
        return (f"Overshoot {value:.1f}% sur {axe} : revoir P/D progressivement, "
                "vérifier le filtre D, ouvrir `step`")
    if code.startswith('OSCILLATION_'):
        peak = _oscillation_value(analysis, axe, 'peak_freq_hz')
        detail = f", pic à {peak:.1f} Hz" if peak is not None else ''
        return (f"Oscillation 5–80 Hz sur {axe} (ratio de bande {value:.2f}{detail}) : "
                "réduire P ou augmenter D prudemment, vérifier le délai du filtre gyro, "
                "ouvrir `setpoint`")
    if code.startswith('GYRO_FILTER_HIGH_'):
        return (f"Filtrage gyro fort sur {axe} (ratio {value:.2f}) : excès de délai possible, "
                "réduire le bruit à la source / revoir le lowpass prudemment, ouvrir `gyro`")
    if code.startswith('VIBRATION_PEAK_'):
        return (f"Pic vibratoire à {value:.1f} Hz sur {axe} : envisager un notch / "
                f"lowpass adapté, ouvrir le spectre `{flag['related_plot']}`")
    return flag['title']


def recommend(analysis: dict) -> list[dict]:
    """Automatic numbered recommendation per detected flag, in the exact same order.

    Each item: {"number": int|None, "flag": str|None,
                "topic": "filter"|"pid"|"data",
                "severity": "info"|"warn",
                "title": str, "message": str,
                "related_plot": "gyro"|"spectra"|"dterm"|"step"|"setpoint"|None}
    `number` = 1..N for flag responses, `None` for the final cautious reminder.
    `recommend(analysis)[i]['flag'] == detect_flags(analysis)[i]['flag']` for i < N.
    Messages are in French to match the project.
    """
    flags = detect_flags(analysis)
    output: list[dict] = []
    for number, flag in enumerate(flags, start=1):
        output.append(_rec_item(
            number,
            flag['flag'],
            flag['topic'],
            flag['severity'],
            flag['title'],
            _message_for_flag(flag, analysis if isinstance(analysis, dict) else {}),
            flag['related_plot'],
        ))

    # Rappel de prudence (toujours en dernier)
    output.append(_rec_item(
        None, None, 'data', 'info', 'Rappel de prudence', REMINDER_MESSAGE,
    ))
    return output
