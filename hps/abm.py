"""Agent-based model of robbery and hot spots policing (Weisburd et al. 2017 rules).

Agents
  Citizens   70,474. Each has attractiveness A ~ N(5.5, 1.2) and self-guardianship
             PG ~ N(5.5, 1.2), kept in 1..10, and a fixed set of activity places
             (cells) drawn by the place weights. Citizens go out and come home (mean
             outing 2 h) so that the share out equals the watch's share (x seasonality,
             lowered by fear); while out they stay at one of their places and move to
             another after about 1 h.
  Offenders  6,519 of the citizens: 326 chronic (motivation 10, no waiting time) and
             6,193 others (motivation U(6, 9), wait U(0, 30) days after each robbery
             and at the start). Arrested offenders are removed for an exponential time.
  Officers   the watch's present-for-duty count x patrol share. Random patrol
             officers stand in a random cell of their beat each tick; hot spot
             officers spend their time share at hot spots (k officers fill k
             different hot spots) and patrol at random otherwise.

Decision (once per tick for every motivated offender who is out), Weisburd's three steps:
  1. another citizen (the potential victim) is in the same cell;
  2. no officer within the deterrence radius (329 ft);
  3. V = A - (PG + (NA - 2) + PC) + M + R >= 20,
     A, PG of the victim; NA citizens in the cell; PC ~ U(-5, 5); M the offender's
     motivation; R the cell's riskiness of location (0..6).
"""
import math

import numpy as np

from .metrics import SERIES, summarize
from .world import watch_of_hour


class ABM:
    """One run. Call step() repeatedly (the live view does) or run_once() to the end."""

    def __init__(self, world, seed):
        self.w = w = world
        p = self.p = world.p
        rng = self.rng = np.random.default_rng(seed)
        n, N, K = w.n, p["population"], p["activity_nodes"]
        self.N, self.K = N, K
        self.dt = p["tick_minutes"] / 60.0
        self.days, self.burn = p["sim_days"], p["burn_in_days"]
        self.init_hs = w.top_cells(w.calib_counts)
        w.set_hotspots(self.init_hs)

        # citizens
        self.A = np.clip(rng.normal(p["attract_mean"], p["attract_sd"], N), 1, 10)
        self.PG = np.clip(rng.normal(p["guard_mean"], p["guard_sd"], N), 1, 10)
        self.nodes = rng.choice(n, size=(N, K), p=w.pi)
        self.jitter = rng.random((N, 2))                    # where in the cell (for drawing)
        self.home = rng.integers(n, size=N)                 # home cell (only used for drawing)
        self.out = np.zeros(N, bool)                        # out in public now?
        self.cur = self.nodes[np.arange(N), rng.integers(K, size=N)]   # current activity cell
        self._started = False
        self.motivation = np.zeros(N)
        self.is_off = np.zeros(N, bool)
        self.chronic = np.zeros(N, bool)
        offs = rng.choice(N, p["n_offenders"], replace=False)
        self.is_off[offs] = True
        self.chronic[offs[: p["n_chronic"]]] = True
        self._set_motivation(offs)
        self.t0 = -self.burn * 24.0
        self.motivated_at = np.full(N, np.inf)
        self.motivated_at[offs] = self.t0 + self._wait(offs)
        self.jail_until = np.full(N, -np.inf)
        self.victim_count = np.zeros(N, np.int32)
        self.offender_count = np.zeros(N, np.int32)

        self.beat_cells = [np.flatnonzero(w.beat == b) for b in range(w.nbeats)]
        self.c_ref = w.calib_total / 365.0
        self.rec = {k: np.zeros(self.days) for k in SERIES}
        self.cells = np.zeros(n)
        self.window = []
        self.fear = 0.0
        self.day_rob = 0
        self.ticks_per_day = int(round(24 / self.dt))
        self.total_ticks = (self.burn + self.days) * self.ticks_per_day
        self.step_no = 0
        self.blocked_police = 0
        self.blocked_score = 0
        self.snapshot = None

    # ------------------------------------------------------------ helpers
    def _set_motivation(self, idx):
        p = self.p
        ch = self.chronic[idx]
        self.motivation[idx] = np.where(ch, p["chronic_motivation"],
                                        self.rng.uniform(p["motivation_min"], p["motivation_max"], idx.size))

    def _wait(self, idx):
        """Waiting time in hours: chronic = fixed, others = U(0, max)."""
        p = self.p
        other = self.rng.uniform(0, p["max_wait_days"], idx.size)
        return np.where(self.chronic[idx], p["chronic_wait_days"], other) * 24.0

    @property
    def done(self):
        return self.step_no >= self.total_ticks

    def time(self):
        t = self.t0 + self.step_no * self.dt
        day = int(math.floor(t / 24.0))
        return t, day, t - 24.0 * day

    # ------------------------------------------------------------ one tick
    def step(self, keep_snapshot=False):
        w, p, rng = self.w, self.p, self.rng
        n, N, K = w.n, self.N, self.K
        t, day, hour = self.time()
        watch = watch_of_hour(int(hour))
        rec_day = day if 0 <= day < self.days else None
        ptr, idx = w.nbr_ptr, w.nbr_idx

        # officers and guarded cells
        total = w.officers_on_duty(day, watch)
        hs, per_beat = w.split_officers(total)
        rand_pos = [rng.choice(self.beat_cells[b], per_beat[b]) for b in range(w.nbeats) if per_beat[b]]
        rand_pos = np.concatenate(rand_pos) if rand_pos else np.zeros(0, int)
        hs_pos = np.zeros(0, int)
        if hs:
            k = rng.binomial(hs, p["hs_time_share"])
            H = w.H
            if k <= H:
                hs_pos = w.hotspots[rng.choice(H, k, replace=False)]
            else:
                hs_pos = np.concatenate([w.hotspots, w.hotspots[rng.integers(H, size=k - H)]])
            rand_pos = np.concatenate([rand_pos, rng.integers(n, size=hs - k)])
        guard = np.zeros(n, bool)
        for c in np.concatenate([rand_pos, hs_pos]):
            guard[idx[ptr[c]:ptr[c + 1]]] = True

        # who is out, and where. Going out is a two-state chain (home / out) whose long-run
        # share out equals the watch's share, so the SD model's P(out) still holds; while out,
        # a citizen stays at one of their places and now and then walks to another.
        p_out = min(w.out_share(watch, day) * (1 - p["fear_effect"] * self.fear), 0.999)
        free = self.jail_until <= t
        if not self._started:
            self.out = (rng.random(N) < p_out) & free
            self._started = True
        else:
            b = 1 - math.exp(-self.dt / p["outing_hours"])           # P(go home this tick)
            a = min(1.0, b * p_out / (1 - p_out))                     # P(go out this tick)
            r = rng.random(N)
            leave = ~self.out & (r < a)
            back = self.out & (r < b)
            move = self.out & ~back & (rng.random(N) < 1 - math.exp(-self.dt / p["dwell_hours"]))
            change = leave | move
            self.cur[change] = self.nodes[np.flatnonzero(change), rng.integers(K, size=int(change.sum()))]
            self.out = (self.out & ~back) | leave
            self.out &= free
        who = np.flatnonzero(self.out)
        where = self.cur[who]
        all_c = np.bincount(where, minlength=n)

        # motivated offenders who are out assess one opportunity each
        omask = self.is_off[who] & (self.motivated_at[who] <= t)
        o_pos = np.flatnonzero(omask)                     # positions in `who`
        o_who, o_where = who[o_pos], where[o_pos]
        has_target = all_c[o_where] >= 2                  # step 1: someone else in the cell
        policed = has_target & guard[o_where]             # step 2: officer nearby
        try_ = has_target & ~guard[o_where]
        rob_cells, rob_victims, rob_off = np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
        n_policed, n_score = int(policed.sum()), 0
        if try_.any():
            o_pos, o_who, o_where = o_pos[try_], o_who[try_], o_where[try_]
            # potential victim: a random other citizen in the same cell
            order = np.argsort(where, kind="stable")
            start = np.searchsorted(where[order], o_where)
            r = (rng.random(o_who.size) * (all_c[o_where] - 1)).astype(int)
            pick = order[start + r]
            same = pick == o_pos                          # drew themself: take the cell's last slot
            pick[same] = order[start[same] + all_c[o_where[same]] - 1]
            victim = who[pick]
            NA = all_c[o_where]
            PC = rng.uniform(-p["pc_range"], p["pc_range"], o_who.size)
            # step 3: victimisation score
            V = self.A[victim] - (self.PG[victim] + (NA - 2) + PC) + self.motivation[o_who] + w.risk[o_where]
            act = V >= p["threshold"]
            n_score = int((~act).sum())
            if act.any():
                o_who, o_where, victim = o_who[act], o_where[act], victim[act]
                arrested = rng.random(o_who.size) < p["p_arrest"]
                jail = t + rng.exponential(p["jail_days"] * 24.0, o_who.size)
                self.jail_until[o_who[arrested]] = jail[arrested]
                base = np.where(arrested, jail, t)
                self.motivated_at[o_who] = base + self._wait(o_who)
                self.day_rob += o_who.size
                rob_cells, rob_victims, rob_off = o_where, victim, o_who
                if p["hs_refresh_days"]:
                    self.window.extend((day, c) for c in o_where)
                if rec_day is not None:
                    self.victim_count[victim] += 1
                    self.offender_count[o_who] += 1
                    np.add.at(self.cells, o_where, 1)
                    self.rec["robberies"][rec_day] += o_who.size
                    z = np.bincount(w.zone[o_where], minlength=4)
                    for zi, name in enumerate(w.ZONES):
                        self.rec[name][rec_day] += z[zi]
                    self.rec["arrests"][rec_day] += arrested.sum()
        if rec_day is not None:
            self.rec["officers on patrol"][rec_day] += total / self.ticks_per_day
            self.blocked_police += n_policed
            self.blocked_score += n_score

        if keep_snapshot:
            self.snapshot = dict(
                t=t, day=day, hour=hour, watch=watch, who=who, where=where,
                offender=self.is_off[who], motivated=omask, rand_pos=rand_pos, hs_pos=hs_pos,
                guard=guard, rob_cells=rob_cells, rob_victims=rob_victims, rob_off=rob_off,
                n_policed=n_policed, n_score=n_score, officers=total)

        self.step_no += 1
        if self.step_no % self.ticks_per_day == 0:
            self._end_of_day(t, day, rec_day)

    def _end_of_day(self, t, day, rec_day):
        p, w, rng = self.p, self.w, self.rng
        self.fear += (self.day_rob / (self.day_rob + p["fear_half_rate"]) - self.fear) / p["fear_delay_days"]
        if p["desist_days"] > 0:
            free_off = np.flatnonzero(self.is_off & (self.jail_until <= t))
            quit_ = free_off[rng.random(free_off.size) < 1 - math.exp(-1 / p["desist_days"])]
            self.is_off[quit_] = False
            self.chronic[quit_] = False
            self.motivation[quit_] = 0
            self.motivated_at[quit_] = np.inf
            rel = self.day_rob / self.c_ref - 1 if self.c_ref > 0 else 0
            rate = p["n_offenders"] / p["desist_days"] * max(0.0, 1 + p["success_effect"] * rel)
            new = rng.poisson(rate)
            cand = np.flatnonzero(~self.is_off)
            if new and cand.size:
                new = rng.choice(cand, min(new, cand.size), replace=False)
                self.is_off[new] = True
                self.chronic[new] = rng.random(new.size) < p["n_chronic"] / p["n_offenders"]
                self._set_motivation(new)
                self.motivated_at[new] = t + self._wait(new)
        R = p["hs_refresh_days"]
        if R > 0 and day + 1 > 0 and (day + 1) % R == 0:
            recent = np.zeros(w.n)
            for d_, c in self.window:
                if d_ > day - R:
                    recent[c] += 1
            self.window = [(d_, c) for d_, c in self.window if d_ > day - R]
            if recent.sum() > 0:
                w.set_hotspots(w.top_cells(recent))
        if rec_day is not None:
            free = self.is_off & (self.jail_until <= t)
            self.rec["offenders free"][rec_day] = free.sum()
            self.rec["offenders motivated"][rec_day] = (free & (self.motivated_at <= t)).sum()
            self.rec["offenders jailed"][rec_day] = (self.is_off & (self.jail_until > t)).sum()
            self.rec["fear"][rec_day] = self.fear
        self.day_rob = 0

    # ------------------------------------------------------------ finish
    def result(self):
        self.w.set_hotspots(self.init_hs)
        vc = self.victim_count[self.victim_count > 0]
        oc = np.sort(self.offender_count[self.offender_count > 0])[::-1]
        k5 = max(1, int(round(0.05 * self.p["n_offenders"])))
        extra = {
            "distinct victims": float(vc.size),
            "share of robberies on repeat victims": float(vc[vc > 1].sum() / vc.sum()) if vc.size else 0.0,
            "share by top 5% of offenders": float(oc[:k5].sum() / oc.sum()) if oc.size else 0.0,
            "share by chronic offenders": float(self.offender_count[self.chronic].sum()
                                                / max(self.offender_count.sum(), 1)),
            "attempts stopped by police": float(self.blocked_police),
            "attempts with score below threshold": float(self.blocked_score),
        }
        return dict(daily=self.rec, cells=self.cells, extra=extra)


def run_once(world, seed, progress=None, stop=None):
    sim = ABM(world, seed)
    while not sim.done:
        sim.step()
        if sim.step_no % (sim.ticks_per_day * 5) == 0:
            if progress:
                progress(sim.step_no / sim.total_ticks)
            if stop is not None and stop.is_set():
                world.set_hotspots(sim.init_hs)
                raise InterruptedError("Stopped")
    return sim.result()


def run(p, world, seed=None, progress=None, stop=None, log=print, first=None):
    """Average of `replications` runs. Returns daily series, cell totals and a summary.

    first: results of runs already done (the app's live run is run 1), so only the rest run here.
    """
    reps = p["replications"]
    seed = p["seed"] if seed is None else seed
    outs = list(first or [])
    for r in range(len(outs), reps):
        sub = (lambda f, r=r: progress((r + f) / reps)) if progress else None
        outs.append(run_once(world, seed + r, sub, stop))
    return combine(world, outs)


def combine(world, outs):
    daily = {k: np.mean([o["daily"][k] for o in outs], 0) for k in SERIES}
    cells = np.mean([o["cells"] for o in outs], 0)
    extra = {k: float(np.mean([o["extra"][k] for o in outs])) for k in outs[0]["extra"]}
    s = summarize(world, daily, cells, extra)
    tot = [o["daily"]["robberies"].sum() for o in outs]
    s["robberies SD across runs"] = float(np.std(tot, ddof=1)) if len(outs) > 1 else float("nan")
    return dict(model="ABM", daily=daily, cells=cells, summary=s,
                runs=[o["daily"]["robberies"] for o in outs])
