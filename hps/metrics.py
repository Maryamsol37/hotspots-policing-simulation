"""Outputs computed the same way for both models."""
import numpy as np

SERIES = ("robberies", "hot spots", "inner buffer", "outer buffer", "rest of district",
          "arrests", "offenders free", "offenders motivated", "offenders jailed", "fear",
          "officers on patrol")


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return 0.0
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def top_share(cells, pct=5):
    v = np.sort(np.asarray(cells, float))[::-1]
    k = max(1, int(round(v.size * pct / 100)))
    return float(v[:k].sum() / v.sum()) if v.sum() > 0 else 0.0


def summarize(world, daily, cells, extra=None):
    p = world.p
    days = len(daily["robberies"])
    tot = float(np.sum(daily["robberies"]))
    years = days / 365.0
    out = {
        "robberies": tot,
        "robberies per year": tot / years,
        "per 100k residents per year": tot / years / p["population"] * 1e5,
        "hot spots": float(np.sum(daily["hot spots"])),
        "inner buffer": float(np.sum(daily["inner buffer"])),
        "outer buffer": float(np.sum(daily["outer buffer"])),
        "rest of district": float(np.sum(daily["rest of district"])),
        "arrests": float(np.sum(daily["arrests"])),
        "share on top 5% cells": top_share(cells),
        "Gini across cells": gini(cells),
        "mean fear": float(np.mean(daily["fear"])),
        "mean officers on patrol": float(np.mean(daily["officers on patrol"])),
    }
    obs = world.observed(days)
    out["observed robberies"] = float(obs["daily"].sum()) if obs["complete"] else float("nan")
    out["observed in hot spots"] = float(obs["cells"][world.zone == 0].sum()) if obs["complete"] else float("nan")
    if extra:
        out.update(extra)
    return out
