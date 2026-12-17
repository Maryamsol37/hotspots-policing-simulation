"""The shared world: one grid, one set of data-driven inputs, one set of rules.

Both models are built on a World, so the area, place riskiness, where people
go, hot spots, buffers, staffing, seasonality and deterrence geometry are
identical for the ABM and the SD model.
"""
import math
from datetime import date, timedelta

import numpy as np

from . import data as D

WATCHES = ("day", "evening", "early morning")
WATCH_HOURS = np.array([8.0, 8.0, 8.0])


def watch_of_hour(h):
    """CPD watches: day 7-15, evening 15-23, early morning 23-7."""
    h = h % 24
    return 0 if 7 <= h < 15 else (1 if 15 <= h < 23 else 2)


def _erf(x):
    """Vectorised erf (Abramowitz and Stegun 7.1.26, error < 1.5e-7)."""
    sgn = np.sign(x)
    a = np.abs(x)
    t = 1 / (1 + 0.3275911 * a)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
             + 0.254829592) * t * np.exp(-a * a)
    return sgn * y


_ROB_CACHE = {}


def robberies(log=print):
    if "df" not in _ROB_CACHE:
        _ROB_CACHE["df"] = D.load_robberies(log)
    return _ROB_CACHE["df"]


class World:
    def __init__(self, p, log=print):
        self.p = p
        self.district = p["district"]
        rob = robberies(log)
        self.rings, beats, self.to_ft = D.load_boundaries(self.district, rob, log)
        g = self.grid = D.build_grid(self.rings, p["cell_size_ft"])
        self.n = g["x"].size
        self.area_km2 = self.n * (p["cell_size_ft"] * 0.3048) ** 2 / 1e6
        self.beat, self.beat_names = D.beat_of_cells(g, beats)
        self.beat_rings = [b[1] for b in beats]
        self.nbeats = len(self.beat_names)
        self.beat_cells = np.bincount(self.beat, minlength=self.nbeats)

        # robberies in this district and scope, placed on the grid
        r = rob[rob["district"] == self.district]
        r = D.filter_scope(r, p["crime_scope"], p["street_locations"])
        r = r[(r["X Coordinate"] > 0) & r["date"].notna()].copy()
        r["cell"] = D.cell_of(g, r["X Coordinate"].values, r["Y Coordinate"].values)
        self.rob = r[r["cell"] >= 0]
        self.rob_outside = int((r["cell"] < 0).sum())

        cy = self.rob[self.rob["date"].dt.year == p["calib_year"]]
        self.calib_counts = np.bincount(cy["cell"], minlength=self.n).astype(float)
        self.calib_total = float(len(cy))
        self.calib_arrest_share = float(cy["arrest"].mean()) if len(cy) else float("nan")
        monthly = np.bincount(cy["date"].dt.month - 1, minlength=12).astype(float)
        self.season_factor = monthly / monthly.mean() if monthly.sum() > 0 else np.ones(12)

        # place riskiness and where people go
        if p["use_data_risk"]:
            self.risk = np.minimum(self.calib_counts, p["max_riskiness"])
        else:
            self.risk = np.zeros(self.n)
        self.rho = self.risk / p["max_riskiness"]
        w = 1.0 + p["place_attraction"] * self.risk
        self.pi = w / w.sum()

        # deterrence disks: for every cell, the cells within the radius
        self.nbr_ptr, self.nbr_idx = self._disks(p["deterrence_ft"])
        self.disk_size = np.diff(self.nbr_ptr)
        # for random patrol in beat b: log P(one officer does not cover cell c)
        cover = np.zeros((self.n, self.nbeats))
        rows = np.repeat(np.arange(self.n), self.disk_size)
        np.add.at(cover, (rows, self.beat[self.nbr_idx]), 1.0)
        self.beat_logmiss = np.log(np.clip(1 - cover / self.beat_cells[None, :], 1e-300, 1))
        self.dist_logmiss = np.log(np.clip(1 - self.disk_size / self.n, 1e-300, 1))

        self.staff = D.load_staffing(self.district)
        self.start = date.fromisoformat(p["start_date"])
        self.set_hotspots(self.top_cells(self.calib_counts))

    # ------------------------------------------------------------ geometry
    def _disks(self, radius_ft):
        g = self.grid
        k = int(math.floor(radius_ft / g["cell"]))
        offs = [(dr, dc) for dr in range(-k, k + 1) for dc in range(-k, k + 1)
                if (dr * dr + dc * dc) * g["cell"] ** 2 <= radius_ft ** 2 + 1e-9]
        lookup = -np.ones((g["nrow"], g["ncol"]), int)
        lookup[g["row"], g["col"]] = np.arange(self.n)
        lists = []
        for i in range(self.n):
            r, c = g["row"][i], g["col"][i]
            cand = [lookup[r + dr, c + dc] for dr, dc in offs
                    if 0 <= r + dr < g["nrow"] and 0 <= c + dc < g["ncol"]]
            lists.append([j for j in cand if j >= 0])
        ptr = np.zeros(self.n + 1, int)
        ptr[1:] = np.cumsum([len(l) for l in lists])
        return ptr, np.fromiter((j for l in lists for j in l), int, ptr[-1])

    def streets(self):
        if not hasattr(self, "_streets"):
            self._streets = D.load_streets(self.to_ft)
        return self._streets

    def top_cells(self, counts):
        """Hot spots: the n cells with most robberies (ties: higher riskiness, then lower id)."""
        n = min(self.p["n_hotspots"], self.n)
        order = np.lexsort((np.arange(self.n), -self.risk, -np.asarray(counts)))
        return np.sort(order[:n])

    def set_hotspots(self, hs):
        p = self.p
        self.hotspots = np.asarray(hs)
        self.H = self.hotspots.size
        d = np.sqrt((self.grid["x"][:, None] - self.grid["x"][self.hotspots][None, :]) ** 2 +
                    (self.grid["y"][:, None] - self.grid["y"][self.hotspots][None, :]) ** 2).min(1)
        zone = np.full(self.n, 3)
        zone[d <= p["buffer2_ft"] + 1e-6] = 2
        zone[d <= p["buffer1_ft"] + 1e-6] = 1
        zone[self.hotspots] = 0
        self.zone = zone
        # number of hot spots inside each cell's deterrence disk
        is_hs = np.zeros(self.n)
        is_hs[self.hotspots] = 1
        self.hs_in_disk = np.add.reduceat(is_hs[self.nbr_idx], self.nbr_ptr[:-1]) \
            if self.nbr_idx.size else np.zeros(self.n)
        self.hs_in_disk[self.disk_size == 0] = 0

    ZONES = ("hot spots", "inner buffer", "outer buffer", "rest of district")

    # ------------------------------------------------------------ time-varying inputs
    def day_date(self, day):
        return self.start + timedelta(days=int(math.floor(day)))

    def season(self, day):
        if not self.p["seasonality"]:
            return 1.0
        return float(self.season_factor[self.day_date(day).month - 1])

    def out_share(self, watch, day=0):
        """Share of citizens out in public (watch base share x monthly seasonality)."""
        p = self.p
        return (p["out_day"], p["out_evening"], p["out_night"])[watch] * self.season(day)

    def officers_on_duty(self, day, watch):
        """Patrol officers on the street in this watch (before the hot spot split)."""
        p = self.p
        d = self.day_date(day)
        key = (d.year, d.month, watch, p["staffing"], p["patrol_share"], p["fixed_officers"],
               p["sim_year"])
        cache = self.__dict__.setdefault("_staff_cache", {})
        if key not in cache:
            cache[key] = self._officers(d, watch)
        return cache[key]

    def _officers(self, d, watch):
        p = self.p
        col = ("present_day", "present_evening", "present_early_morning")[watch]
        if p["staffing"] == "fixed number" or self.staff is None or self.staff.empty:
            n = p["fixed_officers"]
        elif p["staffing"] == "yearly average":
            s = self.staff[self.staff["year"] == d.year]
            n = (s if len(s) else self.staff)[col].mean()
        else:
            s = self.staff[(self.staff["year"] == d.year) & (self.staff["mon"] == d.month)]
            if s.empty:  # outside the staffing file: same month of the nearest year
                s = self.staff[self.staff["mon"] == d.month]
                s = s[s["year"] == s["year"].iloc[(s["year"] - d.year).abs().argmin()]]
            n = float(s[col].iloc[0])
        return int(round(n * p["patrol_share"]))

    def split_officers(self, total):
        """Hot spot officers and random patrol officers per beat (largest remainder)."""
        hs = int(round(total * self.p["hs_officer_share"]))
        rnd = total - hs
        share = self.beat_cells / self.beat_cells.sum() * rnd
        per_beat = np.floor(share).astype(int)
        left = rnd - per_beat.sum()
        if left > 0:
            per_beat[np.argsort(-(share - per_beat))[:left]] += 1
        return hs, per_beat

    # ------------------------------------------------------------ expected-value rules (SD)
    def unguarded(self, total):
        """P(no officer within the deterrence radius) for each cell, for `total` patrol officers.

        Random patrol officers stand in a uniformly random cell of their beat.
        Each hot spot officer is at a hot spot with probability = time share; the
        k officers at hot spots fill k different hot spots (all hot spots once
        k >= H); off-hot-spot time is random patrol anywhere in the district.
        These are the ABM's placement rules, so this is the ABM's expectation.
        """
        hs, per_beat = self.split_officers(total)
        logu = self.beat_logmiss @ per_beat
        if hs > 0:
            tau = self.p["hs_time_share"]
            k = np.arange(hs + 1)
            pk = np.array([math.comb(hs, int(i)) for i in k], float) * tau ** k * (1 - tau) ** (hs - k)
            m = self.hs_in_disk
            acc = np.zeros(self.n)
            for kk, w in zip(k, pk):
                if w < 1e-12:
                    continue
                kk = int(kk)
                j = min(kk, self.H)
                # P(none of the m hot spots near the cell is among the j filled)
                miss = np.ones(self.n)
                for t in range(j):
                    miss *= np.clip((self.H - m - t) / (self.H - t), 0, 1)
                acc += w * miss * np.exp(self.dist_logmiss * (hs - kk))
            return np.exp(logu) * acc
        return np.exp(logu)

    def score_tail(self, chronic):
        """S(y) = P(Attractiveness - PG - PC + Motivation >= y) as a lookup table.

        Victimisation score (Weisburd et al. 2017):
            V = A - (PG + (NA - 2) + PC) + M + R >= threshold
        A ~ N(attract_mean, attract_sd), PG ~ N(guard_mean, guard_sd) (both kept in 1..10;
        the clipping changes less than 0.03% of draws and is ignored here),
        PC ~ U(-r, r), M = chronic motivation or U(min, max).
        """
        p = self.p
        key = (chronic, p["attract_mean"], p["attract_sd"], p["guard_mean"], p["guard_sd"],
               p["pc_range"], p["chronic_motivation"], p["motivation_min"], p["motivation_max"])
        cache = self.__dict__.setdefault("_tail_cache", {})
        if key in cache:
            return cache[key]
        y = np.arange(-60.0, 80.0, 0.02)
        mu = p["attract_mean"] - p["guard_mean"]
        sd = max(math.hypot(p["attract_sd"], p["guard_sd"]), 1e-9)
        r = p["pc_range"]
        pcs = np.linspace(-r, r, 101) if r > 0 else np.array([0.0])
        if chronic:
            ms = np.array([p["chronic_motivation"]])
        else:
            ms = np.linspace(p["motivation_min"], p["motivation_max"], 41)
        shifts = (pcs[:, None] + ms[None, :]).ravel()     # PC symmetric: -PC ~ PC
        tail = np.zeros_like(y)
        for sh in shifts:
            z = (y - mu - sh) / (sd * math.sqrt(2))
            tail += 0.5 * (1 - _erf(z))
        tail /= shifts.size
        cache[key] = (y, tail)
        return cache[key]

    def opportunity(self, lam):
        """P(an offender out in each cell finds a victim and the score passes), both groups.

        lam: expected number of other citizens out in each cell (Poisson, k >= 1 needed).
        With k others, NA = k + 1, so NA - 2 = k - 1. Returns (other offenders, chronic).
        """
        p = self.p
        # enough terms for the busiest cell at the highest share out in public
        top = p["population"] * min(1.0, max(p["out_day"], p["out_evening"], p["out_night"])
                                    * (self.season_factor.max() if p["seasonality"] else 1)) * self.pi.max()
        top = max(top, float(lam.max()))
        kmax = int(30 + top + 8 * math.sqrt(top + 1))
        key = (kmax, p["threshold"], self.p["use_data_risk"]) + tuple(
            p[k] for k in ("attract_mean", "attract_sd", "guard_mean", "guard_sd", "pc_range",
                           "chronic_motivation", "motivation_min", "motivation_max"))
        cache = self.__dict__.setdefault("_smat", {})
        # lam and the score depend on the cell only through its riskiness (0..6), so the
        # sum is done once per riskiness class and copied to the cells.
        cls_risk, cls_of = np.unique(self.risk, return_inverse=True)
        first = np.array([np.flatnonzero(cls_of == i)[0] for i in range(cls_risk.size)])
        if key not in cache:
            k = np.arange(1, kmax + 1)
            need = p["threshold"] - cls_risk[:, None] + (k[None, :] - 1)
            mats = []
            for chronic in (False, True):
                y, tail = self.score_tail(chronic)
                mats.append(np.interp(need, y, tail, left=1.0, right=0.0))
            logf = np.array([math.lgamma(i + 1) for i in k])
            cache.clear()
            cache[key] = (k, logf, mats)
        k, logf, mats = cache[key]
        lt = np.maximum(lam[first], 1e-12)[:, None]
        pk = np.exp(k[None, :] * np.log(lt) - lt - logf[None, :])
        return (pk * mats[0]).sum(1)[cls_of], (pk * mats[1]).sum(1)[cls_of]

    # ------------------------------------------------------------ observed data
    def observed(self, days):
        """Observed daily robberies and per-cell counts over the simulated period."""
        end = self.start + timedelta(days=days)
        r = self.rob[(self.rob["date"].dt.date >= self.start) & (self.rob["date"].dt.date < end)]
        daily = np.bincount((r["date"].dt.date - self.start).map(lambda t: t.days).astype(int),
                            minlength=days)[:days] if len(r) else np.zeros(days)
        # the 2025 file ends on 27 Dec 2025, so allow up to 7 missing days at the end
        covered = (self.rob["date"].dt.date.max() >= end - timedelta(days=8)) if len(self.rob) else False
        return dict(daily=daily.astype(float), cells=np.bincount(r["cell"], minlength=self.n),
                    complete=bool(covered and self.rob["date"].dt.date.min() <= self.start),
                    arrest_share=float(r["arrest"].mean()) if len(r) else float("nan"))


_WORLD = {}
WORLD_KEYS = ("district", "cell_size_ft", "crime_scope", "street_locations", "calib_year",
              "use_data_risk", "max_riskiness", "place_attraction", "deterrence_ft",
              "n_hotspots", "buffer1_ft", "buffer2_ft", "start_date")


def get_world(p, log=print, assign=True):
    """Worlds are cached; a world is rebuilt only when a geometry/data input changes.

    assign=False (used for plotting) leaves the world's current inputs alone."""
    key = tuple(p[k] for k in WORLD_KEYS)
    w = _WORLD.get(key)
    if w is None:
        _WORLD.clear()
        w = World(p, log)
        _WORLD[key] = w
    if assign or w.p is None:
        w.p = p  # the other (non-geometry) inputs can change freely
    return w
