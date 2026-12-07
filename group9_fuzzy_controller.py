# ECE 449 Intelligent Systems Engineering — Group 9
# Fuzzy Kessler controller ("shoot first, dodge only when needed").
#
# Every output of actions() comes from a declarative skfuzzy rule base:
#
#   turn_rate  <- AIM FIS     (heading error to the chosen firing solution)
#                 ESCAPE FIS  (overrides the aim heading when only a turning
#                              manoeuvre avoids an impact)
#   fire       <- FIRE FIS    (how well THIS frame's bullet lines up with an
#                              unclaimed asteroid x how urgent the threat is)
#   thrust     <- THRUST FIS  (time-to-impact if we stay / go forward / reverse)
#   drop_mine  <- MINE FIS    (asteroids caught in the blast x escape safety
#                              x rock size)  — only in the "with mines" variant
#
# The crisp code around the rule bases is "sensing": it turns the raw game
# state into the linguistic inputs (intercept geometry, look-ahead collision
# times). Design rules (from the team):
#   * fire as often as a shot can land, only stop to avoid impact;
#   * threats that are in front of / closing on the ship are handled first;
#   * move backwards only when forward is not an option, and only if the
#     reverse path itself does not cross an asteroid's path.
#
# Two classes are exported:
#   Group9FuzzyController          — uses mines
#   Group9FuzzyControllerNoMines   — never drops mines (drop_mine rule base
#                                    still exists but is not consulted)

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from skfuzzy.control.controlsystem import RuleOrderGenerator
from kesslergame import KesslerController


class _CachedControlSystem(ctrl.ControlSystem):
    """skfuzzy rebuilds the rule-order graph on every access; cache it once (pure speed-up)."""

    @property
    def rules(self):
        gen = self.__dict__.get("_rule_gen")
        if gen is None:
            gen = RuleOrderGenerator(self)
            self.__dict__["_rule_gen"] = gen
        return gen


# Tunable parameters (membership-function breakpoints, weights). Values below
# were evolved by train_ga_group9_fuzzy.py (7 gens x 14 individuals x 8 fresh
# scenarios per gen) and validated on 64 held-out head-to-head games. A GA can
# pass a dict with any subset of these keys to the constructor.
DEFAULT_GENES: Dict[str, float] = {
    # look-ahead / collision sensing
    "horizon": 3.1835,          # s, look-ahead for collision prediction
    "buffer": 7.4634,          # m, extra clearance counted as a collision
    # thrust FIS: time-to-impact memberships (seconds)
    "t_short": 0.8179,          # fully "short" below this
    "t_safe": 2.2777,           # fully "safe" above this
    "hunt_dist": 490.4190,      # m, target farther than this -> creep toward it
    "hunt_thrust": 180.2907,    # m/s^2, creep thrust
    # escape FIS
    "esc_gain": 0.3791,         # s, extra safety a turn must buy to be worth it
    # targeting
    "w_tau": 0.2812,           # weight on bullet flight time vs turn time
    "w_threat": 0.4586,         # s of priority given to an imminent threat
    "threat_T": 1.0000,         # s, look-ahead for "this rock is coming at me"
    "front_bonus": 0.1411,     # s, extra priority for threats in front
    "keep_bonus": 0.0586,      # s, hysteresis for keeping the same target
    # fire FIS (aim quality = heading miss / angular tolerance)
    "q_on": 0.7392,
    "q_off": 1.4214,
    # respawn: only start shooting when this safe
    "respawn_safe": 1.0487,
    # mines
    "mine_hits_need": 4.8121,   # predicted rocks in blast for a "many" verdict
    "mine_escape_safe": 2.5159, # s of predicted safety needed after the drop
    "mine_flee_time": 2.2000,   # s needed to clear a blast from a standing start
}


# escape manoeuvres: heading changes (deg) tried with forward / reverse thrust
_ESC_FWD = (45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
_ESC_REV = (45.0, -45.0, 90.0, -90.0)


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Group9FuzzyController(KesslerController):
    BULLET_SPEED = 800.0
    BULLET_OFFSET = 20.0      # bullets spawn one ship radius ahead of the ship
    DT = 1.0 / 30.0
    MAX_TURN = 180.0          # deg/s
    MAX_THRUST = 480.0
    DRAG = 80.0
    MAX_SPEED = 240.0
    SHIP_R = 20.0
    MINE_BLAST = 150.0
    MINE_FUSE = 3.0

    def __init__(self, genes: Optional[Dict[str, float]] = None, use_mines: bool = True) -> None:
        self.eval_frames = 0
        self.use_mines = use_mines
        self.g = dict(DEFAULT_GENES)
        if genes:
            self.g.update(genes)
        g = self.g  # keep membership breakpoints ordered whatever the GA proposes
        g["t_short"] = max(0.2, g["t_short"])
        g["t_safe"] = max(g["t_safe"], g["t_short"] + 0.3)
        g["horizon"] = max(g["horizon"], g["t_safe"] + 0.2)
        g["q_off"] = max(g["q_off"], g["q_on"] + 0.2)
        self._build_aim_fis()
        self._build_fire_fis()
        self._build_thrust_fis()
        self._build_escape_fis()
        self._build_mine_fis()
        self._prev_target: Optional[Tuple[float, float]] = None
        self._esc_heading: Optional[float] = None

    # ================================================================ FIS
    def _build_aim_fis(self) -> None:
        """Heading error (deg) -> turn rate (deg/s).

        Input sets form a partition of unity and the output sets are narrow,
        equal-width blocks, so centroid defuzzification is an exact weighted
        average: the ship lands on the firing angle in one frame when the error
        is < 6 deg (180 deg/s * 1/30 s) and turns flat-out otherwise.
        """
        err = ctrl.Antecedent(np.arange(-12.0, 12.001, 0.05), "aim_err")
        turn = ctrl.Consequent(np.arange(-200.0, 200.001, 1.0), "turn")
        centers = {"NL": -6.0, "NS": -3.0, "Z": 0.0, "PS": 3.0, "PL": 6.0}
        u = err.universe
        err["NL"] = fuzz.trapmf(u, [-12, -12, -6, -3])
        err["NS"] = fuzz.trimf(u, [-6, -3, 0])
        err["Z"] = fuzz.trimf(u, [-3, 0, 3])
        err["PS"] = fuzz.trimf(u, [0, 3, 6])
        err["PL"] = fuzz.trapmf(u, [3, 6, 12, 12])
        for k, c in centers.items():
            tc = c * 30.0  # deg/s that removes c degrees in one frame
            turn[k] = fuzz.trapmf(turn.universe, [tc - 2, tc - 2, tc + 2, tc + 2])
        rules = [ctrl.Rule(err[k], turn[k]) for k in centers]
        self.aim_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_fire_fis(self) -> None:
        """(aim quality, time to impact) -> fire.

        aim_q = |heading miss| / angular half-width of the target, for the
        bullet that would leave this frame. <1 means the bullet hits.
        """
        g = self.g
        q = ctrl.Antecedent(np.arange(0.0, 4.001, 0.01), "aim_q")
        tti = ctrl.Antecedent(np.arange(0.0, 3.001, 0.01), "tti")
        fire = ctrl.Consequent(np.arange(-1.0, 1.001, 0.02), "fire")
        q_on, q_off = g["q_on"], g["q_off"]
        q["on"] = fuzz.trapmf(q.universe, [0, 0, q_on, 0.5 * (q_on + q_off)])
        q["edge"] = fuzz.trimf(q.universe, [q_on, 0.5 * (q_on + q_off), q_off])
        q["off"] = fuzz.trapmf(q.universe, [0.5 * (q_on + q_off), q_off, 4, 4])
        tti["short"] = fuzz.zmf(tti.universe, 0.4, 1.2)
        tti["long"] = fuzz.smf(tti.universe, 0.4, 1.2)
        fire["N"] = fuzz.trimf(fire.universe, [-1, -1, 0])
        fire["Y"] = fuzz.trimf(fire.universe, [0, 1, 1])
        rules = [
            ctrl.Rule(q["on"], fire["Y"]),                    # bullet will land -> shoot
            ctrl.Rule(q["edge"] & tti["short"], fire["Y"]),   # under threat: take the graze shot
            ctrl.Rule(q["edge"] & tti["long"], fire["N"]),    # calm: wait for the clean shot
            ctrl.Rule(q["off"], fire["N"]),                   # sure miss -> keep cooldown free
        ]
        self.fire_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_thrust_fis(self) -> None:
        """(T_stay, T_fwd, T_rev, T_fwd - T_rev, target distance) -> thrust.

        T_x = predicted time to first impact (s) if we hold that thrust.
        Preference order: stay and shoot > go forward > go backward.
        """
        g = self.g
        H = g["horizon"]
        ts, tf = g["t_short"], g["t_safe"]
        tm = 0.5 * (ts + tf)
        univ = np.arange(0.0, H + 0.001, 0.01)
        t_stay = ctrl.Antecedent(univ, "t_stay")
        t_fwd = ctrl.Antecedent(univ, "t_fwd")
        t_rev = ctrl.Antecedent(univ, "t_rev")
        tdist = ctrl.Antecedent(np.arange(0.0, 1200.001, 1.0), "tdist")
        adv = ctrl.Antecedent(np.arange(-H, H + 0.001, 0.01), "fwd_adv")  # T_fwd - T_rev
        thrust = ctrl.Consequent(np.arange(-480.0, 480.001, 4.0), "thrust")
        for v in (t_stay, t_fwd, t_rev):
            v["short"] = fuzz.trapmf(v.universe, [0, 0, ts, tm])
            v["mid"] = fuzz.trimf(v.universe, [ts, tm, tf])
            v["safe"] = fuzz.trapmf(v.universe, [tm, tf, H, H])
        adv["rev"] = fuzz.zmf(adv.universe, -0.4, 0.0)
        adv["even"] = fuzz.trimf(adv.universe, [-0.3, 0.0, 0.3])
        adv["fwd"] = fuzz.smf(adv.universe, 0.0, 0.4)
        hd = g["hunt_dist"]
        tdist["near"] = fuzz.zmf(tdist.universe, 0.7 * hd, hd)
        tdist["far"] = fuzz.smf(tdist.universe, 0.7 * hd, hd)
        ht = g["hunt_thrust"]
        thrust["rev_hi"] = fuzz.trimf(thrust.universe, [-480, -480, -300])
        thrust["rev_lo"] = fuzz.trimf(thrust.universe, [-400, -220, -40])
        thrust["zero"] = fuzz.trimf(thrust.universe, [-40, 0, 40])
        thrust["hunt"] = fuzz.trimf(thrust.universe, [ht - 60, ht, ht + 60])
        thrust["fwd_lo"] = fuzz.trimf(thrust.universe, [40, 220, 400])
        thrust["fwd_hi"] = fuzz.trimf(thrust.universe, [300, 480, 480])
        S, F, R = t_stay, t_fwd, t_rev
        rules = [
            # calm: stay put and shoot; creep toward far targets if the way is clear
            ctrl.Rule(S["safe"] & tdist["near"], thrust["zero"]),
            ctrl.Rule(S["safe"] & tdist["far"] & F["safe"], thrust["hunt"]),
            ctrl.Rule(S["safe"] & tdist["far"] & ~F["safe"], thrust["zero"]),
        ]
        # Threatened (stay is short/mid). Forward is preferred; reverse only when
        # forward is not clean and the reverse path itself is clear of every
        # asteroid path; if neither is clean, take whichever buys more time.
        rules += [
            ctrl.Rule(S["short"] & F["safe"], thrust["fwd_hi"]),
            ctrl.Rule(S["mid"] & F["safe"], thrust["fwd_lo"]),
            ctrl.Rule(S["short"] & ~F["safe"] & R["safe"], thrust["rev_hi"]),
            ctrl.Rule(S["mid"] & ~F["safe"] & R["safe"], thrust["rev_lo"]),
            ctrl.Rule(S["short"] & ~F["safe"] & ~R["safe"] & adv["fwd"], thrust["fwd_hi"]),
            ctrl.Rule(S["short"] & ~F["safe"] & ~R["safe"] & adv["rev"], thrust["rev_hi"]),
            ctrl.Rule(S["short"] & ~F["safe"] & ~R["safe"] & adv["even"], thrust["zero"]),
            ctrl.Rule(S["mid"] & ~F["safe"] & ~R["safe"] & adv["fwd"], thrust["fwd_lo"]),
            ctrl.Rule(S["mid"] & ~F["safe"] & ~R["safe"] & adv["rev"], thrust["rev_lo"]),
            ctrl.Rule(S["mid"] & ~F["safe"] & ~R["safe"] & adv["even"], thrust["zero"]),
        ]
        self.thrust_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_escape_fis(self) -> None:
        """(best straight-line safety, safety gained by turning) -> escape weight."""
        g = self.g
        H = g["horizon"]
        best = ctrl.Antecedent(np.arange(0.0, H + 0.001, 0.01), "t_best")
        gain = ctrl.Antecedent(np.arange(-H, H + 0.001, 0.01), "t_gain")
        esc = ctrl.Consequent(np.arange(0.0, 1.001, 0.02), "escape")
        ts, tf = g["t_short"], g["t_safe"]
        best["short"] = fuzz.zmf(best.universe, ts, tf)
        best["safe"] = fuzz.smf(best.universe, ts, tf)
        eg = g["esc_gain"]
        gain["none"] = fuzz.zmf(gain.universe, 0.0, eg)
        gain["big"] = fuzz.smf(gain.universe, 0.0, eg)
        esc["aim"] = fuzz.trimf(esc.universe, [0, 0, 0.5])
        esc["turn"] = fuzz.trimf(esc.universe, [0.5, 1, 1])
        rules = [
            ctrl.Rule(best["safe"], esc["aim"]),
            ctrl.Rule(gain["none"], esc["aim"]),
            ctrl.Rule(best["short"] & gain["big"], esc["turn"]),
        ]
        self.escape_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_mine_fis(self) -> None:
        """(rocks in blast at detonation, escape safety, mean rock size) -> drop mine.

        Same idea as mineV2.py (count + size + distance), but the count is of
        rocks predicted to be inside the blast when the 3 s fuse ends, and an
        escape-safety input stops us from mining ourselves.
        """
        g = self.g
        H = g["horizon"]
        hits = ctrl.Antecedent(np.arange(0.0, 15.001, 0.05), "mine_hits")
        esc = ctrl.Antecedent(np.arange(0.0, H + 0.001, 0.01), "mine_escape")
        size = ctrl.Antecedent(np.arange(1.0, 4.001, 0.01), "mine_size")
        drop = ctrl.Consequent(np.arange(-1.0, 1.001, 0.02), "drop")
        need = g["mine_hits_need"]
        hits["few"] = fuzz.zmf(hits.universe, need - 1.5, need)
        hits["some"] = fuzz.trimf(hits.universe, [need - 1.5, need, need + 2.0])
        hits["many"] = fuzz.smf(hits.universe, need, need + 2.0)
        es = g["mine_escape_safe"]
        esc["risky"] = fuzz.zmf(esc.universe, es - 0.6, es)
        esc["safe"] = fuzz.smf(esc.universe, es - 0.6, es)
        size["small"] = fuzz.zmf(size.universe, 1.5, 3.0)
        size["big"] = fuzz.smf(size.universe, 1.5, 3.0)
        drop["N"] = fuzz.trimf(drop.universe, [-1, -1, 0])
        drop["Y"] = fuzz.trimf(drop.universe, [0, 1, 1])
        rules = [
            ctrl.Rule(hits["many"] & esc["safe"], drop["Y"]),
            ctrl.Rule(hits["some"] & esc["safe"] & size["big"], drop["Y"]),
            ctrl.Rule(hits["some"] & size["small"], drop["N"]),
            ctrl.Rule(hits["few"], drop["N"]),
            ctrl.Rule(esc["risky"], drop["N"]),
        ]
        self.mine_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _aim_turn(self, err_deg: float) -> float:
        """Run the aim FIS. Its rule base is written for 30 Hz (6 deg per frame at
        180 deg/s); rescale the error so it stays a one-frame correction at any rate."""
        x = err_deg * (1.0 / 30.0) / self.DT
        self.aim_sim.input["aim_err"] = float(np.clip(x, -12.0, 12.0))
        self.aim_sim.compute()
        return float(self.aim_sim.output["turn"])

    # ============================================================ sensing
    def _bullet_claims(self, game_state, A, mw, mh) -> np.ndarray:
        """Boolean mask: asteroid already on course to be hit by a bullet in flight."""
        n = A.shape[0]
        claimed = np.zeros(n, dtype=bool)
        bullets = game_state["bullets"]
        if not bullets or n == 0:
            return claimed
        B = np.array([(b["position"][0], b["position"][1], b["velocity"][0], b["velocity"][1])
                      for b in bullets], dtype=float)
        bx, by, bvx, bvy = B[:, 0:1], B[:, 1:2], B[:, 2:3], B[:, 3:4]
        # time until each bullet leaves the map (bullets do not wrap)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(bvx > 0, (mw - bx) / bvx, np.where(bvx < 0, -bx / bvx, np.inf))
            ty = np.where(bvy > 0, (mh - by) / bvy, np.where(bvy < 0, -by / bvy, np.inf))
        t_exit = np.minimum(tx, ty)
        dx = A[None, :, 0] - bx
        dy = A[None, :, 1] - by
        wx = A[None, :, 2] - bvx
        wy = A[None, :, 3] - bvy
        r = A[None, :, 4]
        a = wx * wx + wy * wy
        b = 2.0 * (dx * wx + dy * wy)
        c = dx * dx + dy * dy - r * r
        disc = b * b - 4.0 * a * c
        ok = disc >= 0
        t_in = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a), np.inf)
        t_in = np.where(c <= 0, 0.0, t_in)
        hit = ok & (t_in >= 0) & (t_in <= t_exit)
        t_in = np.where(hit, t_in, np.inf)
        first = np.argmin(t_in, axis=1)
        has = np.isfinite(t_in[np.arange(len(bullets)), first])
        claimed[first[has]] = True
        return claimed

    def _firing_solutions(self, sx, sy, svx, svy, heading, A, mw, mh, k_min):
        """Intercept solutions for every asteroid and each of its 9 wrap images.

        Returns per-asteroid best (time_to_hit, aim_angle, tau, valid, k).
        The bullet leaves at the end of frame k (k=1 is this frame), from the
        ship's position then, 20 m ahead of the ship, at 800 m/s.
        """
        dt = self.DT
        bs = self.BULLET_SPEED
        off = self.BULLET_OFFSET
        n = A.shape[0]
        ox = np.array([-mw, 0.0, mw])
        oy = np.array([-mh, 0.0, mh])
        OX, OY = np.meshgrid(ox, oy)
        OX, OY = OX.ravel(), OY.ravel()
        ax = A[:, 0:1] + OX[None, :]
        ay = A[:, 1:2] + OY[None, :]
        avx = A[:, 2:3]
        avy = A[:, 3:4]

        def solve(k):
            t0 = k * dt
            skx = sx + svx * t0
            sky = sy + svy * t0
            dx = ax + avx * t0 - skx
            dy = ay + avy * t0 - sky
            qa = avx * avx + avy * avy - bs * bs
            qb = 2.0 * (dx * avx + dy * avy) - 2.0 * off * bs
            qc = dx * dx + dy * dy - off * off
            disc = np.maximum(qb * qb - 4.0 * qa * qc, 0.0)
            tau = (-qb - np.sqrt(disc)) / (2.0 * qa)
            tau = np.maximum(tau, 0.0)
            ix = ax + avx * (t0 + tau)
            iy = ay + avy * (t0 + tau)
            ang = np.arctan2(iy - sky, ix - skx)
            return ang, tau, ix, iy

        k = np.full((n, 9), float(k_min))
        for _ in range(3):
            ang, tau, ix, iy = solve(k)
            err = np.abs((ang - heading + math.pi) % (2 * math.pi) - math.pi)
            k_turn = np.ceil(np.degrees(err) / (self.MAX_TURN * dt) - 1e-9)
            k = np.maximum(np.maximum(k_turn, 1.0), float(k_min))
        ang, tau, ix, iy = solve(k)
        valid = (ix >= 0) & (ix <= mw) & (iy >= 0) & (iy <= mh)
        t_hit = np.where(valid, k * dt + tau, np.inf)
        best = np.argmin(t_hit, axis=1)
        rows = np.arange(n)
        return (t_hit[rows, best], ang[rows, best], tau[rows, best],
                np.isfinite(t_hit[rows, best]), k[rows, best], ix[rows, best], iy[rows, best])

    def _aim_quality(self, sx, sy, svx, svy, h1, A, mw, mh, claimed) -> float:
        """min |miss| / tolerance for a bullet leaving at the end of this frame with heading h1."""
        dt = self.DT
        bs = self.BULLET_SPEED
        off = self.BULLET_OFFSET
        keep = ~claimed
        if not np.any(keep):
            return 4.0
        Ak = A[keep]
        ox = np.array([-mw, 0.0, mw])
        oy = np.array([-mh, 0.0, mh])
        OX, OY = np.meshgrid(ox, oy)
        ax = Ak[:, 0:1] + OX.ravel()[None, :] + Ak[:, 2:3] * dt
        ay = Ak[:, 1:2] + OY.ravel()[None, :] + Ak[:, 3:4] * dt
        avx, avy, r = Ak[:, 2:3], Ak[:, 3:4], Ak[:, 4:5]
        s1x, s1y = sx + svx * dt, sy + svy * dt
        dx, dy = ax - s1x, ay - s1y
        qa = avx * avx + avy * avy - bs * bs
        qb = 2.0 * (dx * avx + dy * avy) - 2.0 * off * bs
        qc = dx * dx + dy * dy - off * off
        tau = np.maximum((-qb - np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0.0))) / (2 * qa), 0.0)
        ix, iy = ax + avx * tau, ay + avy * tau
        valid = (ix >= 0) & (ix <= mw) & (iy >= 0) & (iy <= mh)
        L = off + bs * tau
        ang = np.arctan2(iy - s1y, ix - s1x)
        miss = np.abs((ang - h1 + math.pi) % (2 * math.pi) - math.pi)
        tol = np.arctan2(np.maximum(r - 1.0, 1.0), np.maximum(L, 1.0))
        qv = np.where(valid, miss / tol, np.inf)
        return float(min(4.0, np.min(qv)))

    def _plan(self, sx, sy, speed, heading, obstacles, mines, mw, mh, cands, t_ignore=0.0):
        """Simulate each candidate manoeuvre; return predicted time to first impact (s).

        cands: list of (thrust, dpsi) — turn by dpsi radians at the max turn
               rate, then hold that heading, while applying `thrust`.
        obstacles: (m,5) rows [x, y, vx, vy, radius] (asteroids + other ships)
        mines: list of (x, y, time_left)
        t_ignore: impacts before this time do not count (respawn shield)
        """
        g = self.g
        H = g["horizon"]
        step = 2.0 * self.DT
        nst = int(round(H / step))
        C = len(cands)
        thr = np.array([c[0] for c in cands], dtype=float)
        dpsi = np.array([c[1] for c in cands], dtype=float)
        wmax = math.radians(self.MAX_TURN)
        v = np.full(C, float(speed))
        px = np.zeros(C)
        py = np.zeros(C)
        PX = np.empty((nst, C))
        PY = np.empty((nst, C))
        times = (np.arange(nst) + 1) * step
        for i in range(nst):
            t_mid = times[i] - 0.5 * step
            h = heading + np.sign(dpsi) * np.minimum(wmax * t_mid, np.abs(dpsi))
            sgn = np.sign(v)
            sgn = np.where(sgn == 0, np.sign(thr), sgn)
            acc = thr - self.DRAG * sgn
            v_new = v + acc * step
            # drag alone cannot reverse the motion
            stop = (np.abs(thr) < self.DRAG) & (np.sign(v_new) != np.sign(v)) & (v != 0)
            v_new = np.where(stop, 0.0, v_new)
            v_new = np.clip(v_new, -self.MAX_SPEED, self.MAX_SPEED)
            vm = 0.5 * (v + v_new)
            px = px + vm * np.cos(h) * step
            py = py + vm * np.sin(h) * step
            v = v_new
            PX[i] = px
            PY[i] = py
        t_imp = np.full(C, H)
        if obstacles.shape[0]:
            # prefilter: keep only obstacles that can reach the disk the ship can reach
            ox = (obstacles[:, 0] - sx + mw / 2) % mw - mw / 2
            oy = (obstacles[:, 1] - sy + mh / 2) % mh - mh / 2
            reach = np.minimum(abs(speed) * times + 0.5 * (self.MAX_THRUST - self.DRAG) * times ** 2,
                               self.MAX_SPEED * times)
            fx = (ox[None, :] + obstacles[None, :, 2] * times[:, None] + mw / 2) % mw - mw / 2
            fy = (oy[None, :] + obstacles[None, :, 3] * times[:, None] + mh / 2) % mh - mh / 2
            rr0 = obstacles[:, 4] + self.SHIP_R + g["buffer"]
            near = (np.hypot(fx, fy) < (reach[:, None] + rr0[None, :])).any(axis=0)
            obstacles = obstacles[near]
        if obstacles.shape[0]:
            ox = (obstacles[:, 0] - sx + mw / 2) % mw - mw / 2
            oy = (obstacles[:, 1] - sy + mh / 2) % mh - mh / 2
            rr = obstacles[:, 4] + self.SHIP_R + g["buffer"]
            # relative positions (steps, cands, obstacles), wrapped
            rx = ox[None, None, :] + obstacles[None, None, :, 2] * times[:, None, None] - PX[:, :, None]
            ry = oy[None, None, :] + obstacles[None, None, :, 3] * times[:, None, None] - PY[:, :, None]
            rx = (rx + mw / 2) % mw - mw / 2
            ry = (ry + mh / 2) % mh - mh / 2
            hit = (rx * rx + ry * ry) < (rr * rr)[None, None, :]
            hit_any = hit.any(axis=2) & (times >= t_ignore)[:, None]  # (steps, cands)
            first = np.where(hit_any.any(axis=0), np.argmax(hit_any, axis=0), -1)
            t_imp = np.where(first >= 0, times[np.maximum(first, 0)] - step, H)
            if t_ignore <= 0.0:
                # already touching now counts as immediate
                d0 = np.hypot(ox, oy) - (obstacles[:, 4] + self.SHIP_R)
                if np.any(d0 < 0):
                    t_imp = np.zeros(C)
        for (mx, my, tl) in mines:
            idx = int(min(nst - 1, max(0, round(tl / step) - 1)))
            dxm = (mx - sx + mw / 2) % mw - mw / 2 - PX[idx]
            dym = (my - sy + mh / 2) % mh - mh / 2 - PY[idx]
            need = self.MINE_BLAST + self.SHIP_R + g["buffer"]
            if tl > H:  # detonation beyond the horizon: must be on the way out
                need -= self.MAX_SPEED * (tl - H)
            bad = np.hypot(dxm, dym) < need
            if tl >= t_ignore:
                # ending inside the blast: report the last moment we could still
                # start running (not the detonation time), so we leave early
                t_mine = max(0.0, min(tl, H) - g["mine_flee_time"])
                t_imp = np.where(bad, np.minimum(t_imp, t_mine), t_imp)
        return np.clip(t_imp, 0.0, H)

    # ============================================================== main
    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        self.eval_frames += 1
        g = self.g
        self.DT = dt = float(game_state["delta_time"]) or (1.0 / 30.0)
        asteroids = game_state["asteroids"]
        if not asteroids:
            return 0.0, 0.0, False, False
        mw, mh = game_state["map_size"]
        sx, sy = ship_state["position"]
        svx, svy = ship_state["velocity"]
        speed = float(ship_state["speed"])
        hdeg = float(ship_state["heading"])
        heading = math.radians(hdeg)
        my_id = ship_state["id"]

        A = np.array([(a["position"][0], a["position"][1], a["velocity"][0], a["velocity"][1],
                       a["radius"], a["size"]) for a in asteroids], dtype=float)
        n = A.shape[0]

        # ---------- obstacles: asteroids + other live ships
        obst = [A[:, :5]]
        for s in game_state["ships"]:
            if s["id"] != my_id:
                obst.append(np.array([[s["position"][0], s["position"][1], s["velocity"][0],
                                       s["velocity"][1], s["radius"]]], dtype=float))
        obstacles = np.vstack(obst)
        mines = [(m["position"][0], m["position"][1], m["remaining_time"]) for m in game_state["mines"]]

        # ---------- threat sensing (relative to a ship that holds its velocity)
        rx = (A[:, 0] - sx + mw / 2) % mw - mw / 2
        ry = (A[:, 1] - sy + mh / 2) % mh - mh / 2
        dvx = A[:, 2] - svx
        dvy = A[:, 3] - svy
        rr = A[:, 4] + self.SHIP_R + g["buffer"]
        a_ = dvx * dvx + dvy * dvy + 1e-9
        b_ = 2 * (rx * dvx + ry * dvy)
        c_ = rx * rx + ry * ry - rr * rr
        disc = b_ * b_ - 4 * a_ * c_
        ttc = np.where(disc >= 0, (-b_ - np.sqrt(np.maximum(disc, 0))) / (2 * a_), np.inf)
        ttc = np.where(c_ <= 0, 0.0, ttc)
        ttc = np.where(ttc < 0, np.inf, ttc)
        rel_bearing = np.abs(_wrap_angle(np.arctan2(ry, rx) - heading)) if n else np.zeros(0)
        in_front = rel_bearing < math.radians(60)

        # ---------- targeting
        claimed = self._bullet_claims(game_state, A, mw, mh)
        cooldown = 0.0 if ship_state["can_fire"] else float(ship_state["fire_cooldown"])
        k_min = int(round(cooldown / dt)) + 1 if cooldown > 1e-9 else 1
        t_hit, aim_ang, tau, valid, kk, ix, iy = self._firing_solutions(
            sx, sy, svx, svy, heading, A, mw, mh, k_min)
        threat = np.clip(1.0 - ttc / g["threat_T"], 0.0, 1.0)
        cost = (kk * dt + g["w_tau"] * tau
                - g["w_threat"] * threat
                - g["front_bonus"] * threat * in_front)
        if self._prev_target is not None:
            px, py = self._prev_target
            d_prev = np.hypot(A[:, 0] - px, A[:, 1] - py)
            cost = cost - g["keep_bonus"] * (d_prev < 6.0)
        cost = np.where(valid & ~claimed, cost, np.inf)
        tgt = int(np.argmin(cost))
        has_target = bool(np.isfinite(cost[tgt]))
        if has_target:
            self._prev_target = (A[tgt, 0] + A[tgt, 2] * dt, A[tgt, 1] + A[tgt, 3] * dt)
            aim_err = math.degrees(_wrap_angle(aim_ang[tgt] - heading))
            tdist = float(math.hypot(ix[tgt] - sx, iy[tgt] - sy))
        else:
            self._prev_target = None
            # nothing shootable: face the nearest rock so we are ready
            j = int(np.argmin(np.hypot(rx, ry)))
            aim_err = math.degrees(_wrap_angle(math.atan2(ry[j], rx[j]) - heading))
            tdist = float(math.hypot(rx[j], ry[j]))

        aim_turn = self._aim_turn(aim_err)

        # ---------- look-ahead: stay / forward / reverse while aiming, plus
        # "turn to a new heading and go" escapes
        respawn_left = float(ship_state["respawn_time_left"])
        aim_psi = math.radians(aim_err)
        cands = [(0.0, aim_psi), (self.MAX_THRUST, aim_psi), (-self.MAX_THRUST, aim_psi)]
        cands += [(self.MAX_THRUST, math.radians(d)) for d in _ESC_FWD]
        cands += [(-self.MAX_THRUST, math.radians(d)) for d in _ESC_REV]
        T = self._plan(sx, sy, speed, heading, obstacles, mines, mw, mh, cands, t_ignore=respawn_left)
        t_stay, t_fwd, t_rev = float(T[0]), float(T[1]), float(T[2])

        self.thrust_sim.input["t_stay"] = t_stay
        self.thrust_sim.input["t_fwd"] = t_fwd
        self.thrust_sim.input["t_rev"] = t_rev
        self.thrust_sim.input["tdist"] = float(np.clip(tdist, 0, 1200))
        self.thrust_sim.input["fwd_adv"] = t_fwd - t_rev
        self.thrust_sim.compute()
        thrust = float(self.thrust_sim.output["thrust"])
        turn_rate = aim_turn

        t_best_straight = max(t_stay, t_fwd, t_rev)
        # escape candidates: small bonus for sticking with the previous escape heading
        Te = T[3:].copy()
        if self._esc_heading is not None:
            abs_h = np.array([heading + c[1] for c in cands[3:]])
            near_prev = np.abs(_wrap_angle(abs_h - self._esc_heading)) < math.radians(30)
            Te = Te + 0.15 * near_prev
        j_turn = 3 + int(np.argmax(Te))
        escaping = False
        if t_best_straight < g["t_safe"]:
            self.escape_sim.input["t_best"] = t_best_straight
            self.escape_sim.input["t_gain"] = float(T[j_turn] - t_best_straight)
            self.escape_sim.compute()
            if self.escape_sim.output["escape"] > 0.5:
                escaping = True
                thrust = cands[j_turn][0]
                self._esc_heading = heading + cands[j_turn][1]
                turn_rate = self._aim_turn(math.degrees(cands[j_turn][1]))
        if not escaping:
            self._esc_heading = None

        # ---------- fire
        h1 = heading + math.radians(turn_rate) * dt
        q = self._aim_quality(sx, sy, svx, svy, h1, A, mw, mh, claimed)
        self.fire_sim.input["aim_q"] = q
        self.fire_sim.input["tti"] = float(min(t_stay, 3.0))
        self.fire_sim.compute()
        fire = bool(self.fire_sim.output["fire"] > 0.0)

        # respawn invulnerability ends when we shoot: only shoot once the chosen
        # manoeuvre is predicted to stay clear without the shield
        if respawn_left > 0.0:
            if escaping:
                j = j_turn
            elif thrust > 200.0:
                j = 1
            elif thrust < -200.0:
                j = 2
            else:
                j = 0
            t_chosen = float(self._plan(sx, sy, speed, heading, obstacles, mines, mw, mh, [cands[j]])[0])
            if t_chosen < g["respawn_safe"]:
                fire = False

        # ---------- mines
        drop_mine = False
        if (self.use_mines and ship_state["can_deploy_mine"] and int(ship_state["mines_remaining"]) != 0
                and float(ship_state["respawn_time_left"]) <= 0.0 and not mines):
            drop_mine = self._mine_decision(sx, sy, speed, heading, A, obstacles, mw, mh, aim_psi)

        thrust = float(np.clip(thrust, -self.MAX_THRUST, self.MAX_THRUST))
        turn_rate = float(np.clip(turn_rate, -self.MAX_TURN, self.MAX_TURN))
        return thrust, turn_rate, fire, drop_mine

    def _mine_decision(self, sx, sy, speed, heading, A, obstacles, mw, mh, aim_psi) -> bool:
        g = self.g
        fuse = self.MINE_FUSE
        # rocks predicted inside the blast when the fuse ends
        fx = (A[:, 0] + A[:, 2] * fuse - sx + mw / 2) % mw - mw / 2
        fy = (A[:, 1] + A[:, 3] * fuse - sy + mh / 2) % mh - mh / 2
        inside = np.hypot(fx, fy) < (self.MINE_BLAST + A[:, 4])
        n_in = int(np.sum(inside))
        if n_in < max(1, g["mine_hits_need"] - 1.5):
            return False
        # escape safety with the hypothetical mine under us
        cands = [(self.MAX_THRUST, aim_psi), (-self.MAX_THRUST, aim_psi)]
        cands += [(self.MAX_THRUST, math.radians(d)) for d in _ESC_FWD]
        T = self._plan(sx, sy, speed, heading, obstacles, [(sx, sy, fuse)], mw, mh, cands)
        self.mine_sim.input["mine_hits"] = float(min(n_in, 15))
        self.mine_sim.input["mine_escape"] = float(np.max(T))
        self.mine_sim.input["mine_size"] = float(np.mean(A[inside, 5]))
        self.mine_sim.compute()
        return bool(self.mine_sim.output["drop"] > 0.0)

    @property
    def name(self) -> str:
        return "Group9 Fuzzy" if self.use_mines else "Group9 Fuzzy (no mines)"


class Group9FuzzyControllerNoMines(Group9FuzzyController):
    def __init__(self, genes: Optional[Dict[str, float]] = None) -> None:
        super().__init__(genes=genes, use_mines=False)

