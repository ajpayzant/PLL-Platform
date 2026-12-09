"""Odds maths shared by the app tables and the BOSS export.

Every price comes from one object per player-stat: the ge-ladder [P(X>=1), ..., P(X>=K)] read off the
model's simulated distribution. O/U and X+ are the same events (Over k.5 == (k+1)+), so pricing both off
the ladder keeps them consistent.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

MIN_SIM_SUPPORT = 50     # each side of a market needs this many sims before its probability means anything
MIN_PRICE_PROB = 0.02    # offered prices are formed inside [2%, 98%]; thinner tails are not offerable


def ladder(dist: np.ndarray, max_k: int) -> List[float]:
    """[P(X>=1), ..., P(X>=max_k)] — raw, monotone, unclamped."""
    a = np.asarray(dist, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return [0.0] * max_k
    return [float(np.count_nonzero(a >= k) / a.size) for k in range(1, max_k + 1)]


def ladder_len(dist: np.ndarray, floor: int = 3) -> int:
    """Ladder length that covers the whole simulated range (so no line is ever silently priced at 0%)."""
    a = np.asarray(dist, dtype=float)
    a = a[np.isfinite(a)]
    return max(floor, int(a.max()) if a.size else floor)


def p_over(lad: Sequence[float], line: float) -> Optional[float]:
    """P(Over line) for a .5 line; None when the line is beyond the ladder (unpriced, not 0%)."""
    k = int(math.floor(line))            # Over k.5  ==  X >= k+1  ==  lad[k]
    if k < 0:
        return 1.0
    if k >= len(lad):
        return None
    return float(lad[k])


def balanced_line(lad: Sequence[float]) -> float:
    """The .5 line whose P(Over) is closest to 50%."""
    best, best_d = 0.5, 2.0
    for k in range(len(lad)):
        d = abs(lad[k] - 0.5)
        if d < best_d:
            best, best_d = k + 0.5, d
    return best


def offerable(p: float, n_sims: int) -> tuple[bool, str]:
    if n_sims <= 0:
        return False, "no simulated distribution"
    over = int(round(p * n_sims))
    if over < MIN_SIM_SUPPORT:
        return False, f"thin over tail ({over} of {n_sims} sims)"
    if n_sims - over < MIN_SIM_SUPPORT:
        return False, f"thin under tail ({n_sims - over} of {n_sims} sims)"
    return True, ""


def with_hold(p_yes: float, hold: float) -> tuple[float, float]:
    """Two-way market: clamp the fair probability into the priceable band, then spread the hold
    proportionally. Returns the (yes, no) probabilities to quote; they sum to 1 + hold."""
    p = min(max(p_yes, MIN_PRICE_PROB), 1 - MIN_PRICE_PROB)
    return p * (1 + hold), (1 - p) * (1 + hold)


def american(p: float) -> str:
    """Probability -> American odds. Even money is always '+100' (no -100/+100 flip at 50%)."""
    p = min(max(float(p), 0.001), 0.999)
    if p > 0.5:
        v = int(round(p / (1 - p) * 100))
        return "+100" if v <= 100 else f"-{v}"
    return f"+{int(round((1 - p) / p * 100))}"
