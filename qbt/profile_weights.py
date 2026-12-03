"""The Security review's investor profiles, as weights the Backtest can use.

The Backtest takes weights as text ("XIC.TO:18, VFV.TO:27, ..."), in the
Fixed Weights model and in a "Blend of several" benchmark. This module turns
the profiles of `config/profiles.yaml` (and the saved custom ones in
`config/profiles_custom.yaml`) into that text, so a profile is picked from a
list instead of typed each time. The profiles stay defined in one place.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .security_review.config import ConfigError, Profile, ProfilesConfig, load_profiles


def config() -> Optional[ProfilesConfig]:
    try:
        return load_profiles()
    except (ConfigError, OSError):
        return None


def profiles(equity_mix: Optional[Dict[str, float]] = None) -> Dict[str, Profile]:
    """Label -> profile: the presets first, then saved custom profiles.
    `equity_mix` (equity block key -> share, summing to 1) replaces the
    configured equity sleeve mix in the preset profiles."""
    pc = config()
    if pc is None:
        return {}
    if equity_mix:
        pc = pc.with_equity_mix(equity_mix)
    return {p.describe(): p for p in pc.profiles.values()}


def mix_from_percent(pct: Dict[str, float]) -> Optional[Dict[str, float]]:
    """Percent inputs per equity block -> shares summing to 1 (scaled when
    they do not add to 100); None when they add to 0."""
    tot = sum(max(float(v), 0.0) for v in pct.values())
    if tot <= 0:
        return None
    return {k: float(v) / tot for k, v in pct.items() if float(v) > 0}


def weights_spec(p: Profile) -> str:
    """'XIC.TO:0.18, VFV.TO:0.27, ...': fractions summing to 1, the format
    both the Fixed Weights model (which does not rescale) and the benchmark
    blend read."""
    def frac(w: float) -> str:
        return f"{w:.4f}".rstrip("0").rstrip(".")
    return ", ".join(f"{t}:{frac(w)}" for t, w in p.weights.items() if w > 0)


def weights_words(p: Profile) -> str:
    """'XIC.TO 18%, VFV.TO 27%, ...' for display."""
    return ", ".join(f"{t} {w * 100:.4g}%" for t, w in p.weights.items() if w > 0)


def merge_tickers(box: str, tickers: List[str]) -> str:
    """The symbols box with any missing tickers appended, one per line."""
    have = [t.strip().upper() for t in box.replace(",", "\n").replace(";", "\n").split("\n")
            if t.strip()]
    return "\n".join(have + [t for t in tickers if t.upper() not in have])
