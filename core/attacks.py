"""
GPS spoofing attacks against the localization filter. These mirror real GPS-spoofing
techniques used against autonomous vehicles / drones:

- DRIFT : slowly walk the reported position away from truth (stealthy — the classic attack
          that beats naive threshold checks because each step looks small).
- JUMP  : a sudden teleport / offset (crude but fast).
- REPLAY: freeze/replay an old position so the vehicle thinks it's stationary or elsewhere.

Each takes the clean GPS dict {k:[px,py]} and returns a tampered copy.
"""
import numpy as np


def drift(gps, start_k, rate=1.5, dt=0.1, direction=(1.0, 0.0)):
    d = np.array(direction, dtype=float)
    out = {k: v.copy() for k, v in gps.items()}
    for k in out:
        if k >= start_k:
            out[k] = out[k] + d * rate * ((k - start_k) * dt)
    return out


def jump(gps, at_k, offset=(25.0, 18.0)):
    off = np.array(offset, dtype=float)
    out = {k: v.copy() for k, v in gps.items()}
    for k in out:
        if k >= at_k:
            out[k] = out[k] + off
    return out


def replay(gps, start_k, freeze_k=None):
    out = {k: v.copy() for k, v in gps.items()}
    keys = sorted(out)
    freeze_k = freeze_k if freeze_k is not None else start_k
    frozen = out.get(freeze_k, out[keys[0]]).copy()
    for k in keys:
        if k >= start_k:
            out[k] = frozen.copy()
    return out
