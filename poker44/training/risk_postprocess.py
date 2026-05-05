"""Risk-score post-processing helpers for the Poker44 miner.

The miner's outward-facing ``risk_scores`` are produced by applying a
temperature transform on top of the chunk classifier's ``predict_proba``
output. This module isolates that math so it is testable in isolation
and so any future post-processing (e.g. blending, monotone calibration)
can grow here without touching the inference path in ``neurons/miner.py``.
"""

from __future__ import annotations

import math
from typing import Final

_PROB_FLOOR: Final[float] = 1e-12


def temperature_scale_probability(p: float, temperature: float) -> float:
    """Apply temperature scaling to a binary probability.

    The transform operates in logit space:

        out = sigmoid(logit(p) / T)

    Behavioural reminders:

    * ``T > 1`` softens the score toward ``0.5`` (more uncertainty).
    * ``T < 1`` sharpens the score toward ``0`` or ``1``.
    * Non-positive or non-finite ``T`` is treated as ``T == 1`` (no-op).
    * ``p`` is clamped to ``[PROB_FLOOR, 1 - PROB_FLOOR]`` to avoid blow-ups
      at the boundaries.
    * Non-finite ``p`` falls back to ``0.5``.

    Returns a finite float in ``[0.0, 1.0]``.
    """
    if not math.isfinite(p):
        return 0.5

    clamped = max(_PROB_FLOOR, min(1.0 - _PROB_FLOOR, float(p)))

    t_value = temperature
    if not math.isfinite(t_value) or t_value <= 0.0:
        t_value = 1.0
    if abs(t_value - 1.0) < 1e-9:
        return float(clamped)

    logit = math.log(clamped / (1.0 - clamped))
    scaled = logit / t_value

    if scaled >= 0.0:
        denom = 1.0 + math.exp(-scaled)
        out = 1.0 / denom
    else:
        num = math.exp(scaled)
        out = num / (1.0 + num)

    return float(max(0.0, min(1.0, out)))
