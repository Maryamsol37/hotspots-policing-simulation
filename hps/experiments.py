"""Calibration, the Weisburd conditions, and parameter sweeps (used by the GUI)."""
import math

import numpy as np

from . import abm, sd
from .params import CONDITIONS, full
from .world import get_world


def run_model(model, p, progress=None, stop=None, log=print, **kw):
    """p: the app's inputs (the fixed constants are added here).

    Extra keywords go to the model: on_step for SD (live graph), seed_offset/first for ABM.
    """
    p = full(p)
    w = get_world(p, log)
    return (abm.run if model == "ABM" else sd.run)(p, w, progress=progress, stop=stop, log=log, **kw)


def target_count(p, log=print):
    """Observed robberies over the simulated period (falls back to the calibration-year rate)."""
    p = full(p)
    w = get_world(p, log)
    obs = w.observed(p["sim_days"])
    if obs["complete"]:
        return float(obs["daily"].sum())
    return w.calib_total * p["sim_days"] / 365.0


def calibrate(model, p, progress=None, stop=None, log=print, tol=0.01, max_iter=14):
    """Find the victimisation score threshold that reproduces the observed count.

    Weisburd et al. (2017) chose the threshold (20) the same way, to give realistic
    robbery rates. The count falls as the threshold rises, so this is a bracketing
    search with linear interpolation.
    """
    target = target_count(p, log)
    q = dict(p)

    def f(th):
        q["threshold"] = th
        v = run_model(model, q, stop=stop, log=log)["summary"]["robberies"]
        log(f"  threshold {th:.3f}: {v:.1f} robberies (target {target:.0f})")
        return v

    th = p["threshold"]
    v = f(th)
    lo, hi = None, None          # lo: threshold giving too many, hi: too few
    step = 1.0
    it = 0
    while abs(v - target) > tol * target and it < max_iter:
        it += 1
        if v > target:
            lo = (th, v)
        else:
            hi = (th, v)
        if lo and hi:
            frac = (lo[1] - target) / (lo[1] - hi[1]) if lo[1] != hi[1] else 0.5
            th = lo[0] + min(max(frac, 0.1), 0.9) * (hi[0] - lo[0])
        else:
            th = th + step if v > target else th - step
            step *= 2
        v = f(th)
        if progress:
            progress(it / max_iter)
    return th, v, target


def conditions(models, p, progress=None, stop=None, log=print):
    """Run the four Weisburd et al. (2017) conditions for each model."""
    out = {}
    jobs = [(m, name) for m in models for name in CONDITIONS]
    for i, (m, name) in enumerate(jobs):
        q = dict(p)
        q.update(CONDITIONS[name])
        log(f"{m}: {name}...")
        sub = (lambda f, i=i: progress((i + f) / len(jobs))) if progress else None
        out[(m, name)] = run_model(m, q, sub, stop, log)
    return out


def sweep(models, p, key, values, progress=None, stop=None, log=print):
    out = []
    jobs = [(m, v) for m in models for v in values]
    for i, (m, v) in enumerate(jobs):
        q = dict(p)
        q[key] = v
        log(f"{m}: {key} = {v}...")
        sub = (lambda f, i=i: progress((i + f) / len(jobs))) if progress else None
        out.append((m, v, run_model(m, q, sub, stop, log)))
    return out
