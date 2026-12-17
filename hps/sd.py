"""System dynamics model of the same district: the aggregate (expected-value) form of the ABM.

Stocks (people unless noted), for regular (r) and chronic (c) offenders:
  U_g  free offenders waiting (not motivated); mean wait W_g (other: max/2, chronic: 0)
  M_g  free motivated offenders
  J_g  offenders removed after arrest
  F    public fear (index 0..1)

Flows, with C_g = M_g * r(t) robberies per day by group g:
  dU_g/dt = -U_g/W_g + C_g (1 - p_arrest) + J_g/T_jail - U_g/T_career + recruit_g
  dM_g/dt =  U_g/W_g - C_g - M_g/T_career
  dJ_g/dt =  C_g p_arrest - J_g/T_jail
  dF/dt   = (C/(C + C_half) - F) / T_fear

r_g(t), the robbery rate of one motivated offender, is computed from the same
grid and rules as the ABM: for every watch and cell, decisions per hour x
P(out) x P(at the cell) x P(no officer within the radius) x P(a victim is there
and V = A - (PG + NA - 2 + PC) + M + R >= threshold), summed over cells and the
24 hours of a day. NA is Poisson; A - PG is normal; PC and M are uniform.
Chronic offenders (W = 0) go straight back to motivated.
The per-cell part also gives expected robberies by cell, hot spot and buffer.

Solved with Euler or RK2 (Heun) at step dt (days).
"""
import math

import numpy as np

from .metrics import SERIES, summarize
from .world import WATCH_HOURS


class SDModel:
    """Group 0 = other offenders, group 1 = chronic offenders."""

    def __init__(self, world):
        self.w = world
        p = world.p
        self.p = p
        self.N = p["population"]
        self.O0 = float(p["n_offenders"])
        self.n_g = np.array([p["n_offenders"] - p["n_chronic"], p["n_chronic"]], float)
        self.share = self.n_g / self.O0
        # mean waiting time: other offenders U(0, max) -> mean max/2; chronic fixed
        self.W = np.array([p["max_wait_days"] / 2, p["chronic_wait_days"]])
        self.instant = self.W <= 0          # no waiting: back to motivated at once
        self.c_ref = world.calib_total / 365.0
        self.per_hour = 60.0 / p["tick_minutes"]   # decisions per hour, as in the ABM
        self._ug = {}
        self.hs_version = 0

    def unguarded(self, total):
        key = (total, self.hs_version)
        if key not in self._ug:
            self._ug[key] = self.w.unguarded(total)
        return self._ug[key]

    def cell_rate(self, t, y):
        """Robberies per day per motivated offender of each group, by cell (2 x n)."""
        w, p = self.w, self.p
        F = y[6]
        jailed = y[4:6].sum()
        day = math.floor(t)
        rate = np.zeros((2, w.n))
        for watch in range(3):
            p_out = w.out_share(watch, day) * (1 - p["fear_effect"] * F)
            lam = max(self.N - jailed - 1, 0) * p_out * w.pi     # other citizens out, per cell
            ug = self.unguarded(w.officers_on_duty(day, watch))
            base = WATCH_HOURS[watch] * self.per_hour * p_out * w.pi * ug
            opp_other, opp_chronic = w.opportunity(lam)
            rate[0] += base * opp_other
            rate[1] += base * opp_chronic
        return rate

    def deriv(self, t, y):
        p = self.p
        U, M, J, F = y[0:2], y[2:4], y[4:6], y[6]
        rc = self.cell_rate(t, y)
        r = rc.sum(1)
        C_g = M * r
        C = C_g.sum()
        dy = np.zeros_like(y)
        des = 1 / p["desist_days"] if p["desist_days"] > 0 else 0.0
        rec = 0.0
        if des:
            rec = self.O0 * des * max(0.0, 1 + p["success_effect"] * (C / self.c_ref - 1 if self.c_ref else 0))
        back = C_g * (1 - p["p_arrest"]) + J / p["jail_days"] + rec * self.share   # into "waiting"
        wake = np.where(self.instant, 0.0, U / np.where(self.instant, 1.0, self.W))
        dy[0:2] = np.where(self.instant, 0.0, back) - wake - U * des
        dy[2:4] = wake + np.where(self.instant, back, 0.0) - C_g - M * des
        dy[4:6] = C_g * p["p_arrest"] - J / p["jail_days"]
        dy[6] = (C / (C + p["fear_half_rate"]) - F) / p["fear_delay_days"]
        # accumulators: total, arrests, by cell
        dy[7] = C
        dy[8] = C * p["p_arrest"]
        dy[9:] = M @ rc
        return dy

    def run(self, progress=None, stop=None, dt=None, method=None, on_step=None):
        """on_step(t, y), if given, is called after every step (the app's live graph uses it)."""
        w, p = self.w, self.p
        dt = p["dt_days"] if dt is None else dt
        method = p["method"] if method is None else method
        days, burn = p["sim_days"], p["burn_in_days"]
        init_hs = w.top_cells(w.calib_counts)
        w.set_hotspots(init_hs)
        y = np.zeros(9 + w.n)
        # start: other offenders waiting (ABM: U(0, max) days), chronic motivated if no wait
        y[0:2] = np.where(self.instant, 0.0, self.n_g)
        y[2:4] = np.where(self.instant, self.n_g, 0.0)
        t, t_end = -float(burn), float(days)
        ts, cum, states, zones_hist = [t], [y[7:].copy()], [y[:7].copy()], [w.zone.copy()]
        officers = []
        R = p["hs_refresh_days"]
        next_refresh = R if R > 0 else np.inf
        last_cells = None
        steps = int(math.ceil((t_end - t) / dt - 1e-9))
        for i in range(steps):
            h = min(dt, t_end - t)
            k1 = self.deriv(t, y)
            if method == "Euler":
                y = y + h * k1
            else:
                k2 = self.deriv(t + h, y + h * k1)
                y = y + h * (k1 + k2) / 2
            y[:7] = np.maximum(y[:7], 0)
            t += h
            ts.append(t)
            cum.append(y[7:].copy())
            states.append(y[:7].copy())
            zones_hist.append(w.zone.copy())
            if t >= 0 and last_cells is None:
                last_cells = y[9:].copy()
            if R > 0 and t >= next_refresh - 1e-9:
                recent = y[9:] - last_cells
                if recent.sum() > 0:
                    w.set_hotspots(w.top_cells(recent))
                    self.hs_version += 1
                last_cells = y[9:].copy()
                next_refresh += R
            if on_step is not None:
                on_step(t, y)
            if progress and i % 20 == 0:
                progress((i + 1) / steps)
            if stop is not None and stop.is_set():
                raise InterruptedError("Stopped")

        ts = np.array(ts)
        cum = np.array(cum)
        states = np.array(states)
        grid_days = np.arange(0, days + 1)
        # cumulative quantities interpolated at midnight, then differenced
        ci = np.column_stack([np.interp(grid_days, ts, cum[:, j]) for j in range(cum.shape[1])])
        per_day = np.diff(ci, axis=0)
        rec = {k: np.zeros(days) for k in SERIES}
        rec["robberies"] = per_day[:, 0]
        rec["arrests"] = per_day[:, 1]
        cells_daily = per_day[:, 2:]
        # zones: use the hot spot set in force at the start of each day
        step_of_day = np.searchsorted(ts, grid_days[:-1], side="right") - 1
        for d in range(days):
            z = zones_hist[step_of_day[d]]
            zc = np.bincount(z, weights=cells_daily[d], minlength=4)
            for zi, name in enumerate(w.ZONES):
                rec[name][d] = zc[zi]
        mid = grid_days[:-1] + 0.5
        U = np.interp(mid, ts, states[:, 0] + states[:, 1])
        M = np.interp(mid, ts, states[:, 2] + states[:, 3])
        rec["offenders free"] = U + M
        rec["offenders motivated"] = M
        rec["offenders jailed"] = np.interp(mid, ts, states[:, 4] + states[:, 5])
        rec["fear"] = np.interp(mid, ts, states[:, 6])
        rec["officers on patrol"] = np.array([np.mean([w.officers_on_duty(d, k) for k in range(3)])
                                              for d in range(days)])
        cells = cells_daily.sum(0)
        w.set_hotspots(init_hs)
        s = summarize(w, rec, cells)
        return dict(model="SD", daily=rec, cells=cells, summary=s, t=ts, states=states)


def run(p, world, progress=None, stop=None, log=print, on_step=None):  # p already includes FIXED
    return SDModel(world).run(progress, stop, on_step=on_step)


def step_size_study(p, world, steps=(4.0, 2.0, 1.0, 0.5, 0.25), reference=1 / 16):
    """Error of Euler and RK2 against a fine RK2 run, for the report."""
    ref = SDModel(world).run(dt=reference, method="RK2")["daily"]["robberies"].sum()
    rows = []
    for m in ("Euler", "RK2"):
        for h in steps:
            v = SDModel(world).run(dt=h, method=m)["daily"]["robberies"].sum()
            rows.append(dict(method=m, dt=h, robberies=v, abs_error=abs(v - ref)))
    return ref, rows
