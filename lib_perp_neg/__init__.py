"""Perp-Neg guidance for Forge Neo: the parts that do not depend on the UI."""

MAX_SCALE = 5.0
DEFAULT_SCALE = 1.0

AUTO_SHARE = 0.1
"""Auto: guiding stops once the correction has fallen below this share of the largest one of the pass."""


def clamp(value, low: float, high: float, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    if value != value:  # NaN
        return fallback
    return max(low, min(high, value))
