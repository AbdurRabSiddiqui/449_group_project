# ECE 449 — Group 9 experimental v3 — aggressive shoot + soft dodge. Winning baseline lives in
# team_controller_group9.py — do not overwrite that file for Canvas yet.
#
# Same survival / aim / dodge stack as v1, plus directional mine drops:
# when many small rocks pack into ONE sector (post-split debris fan),
# drop a mine into that pack and flee the opposite way. Big rocks in the
# blast will split → extra flee time so we clear the new debris.

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from skfuzzy.control.controlsystem import RuleOrderGenerator
from kesslergame import KesslerController


class _CachedControlSystem(ctrl.ControlSystem):
    """ControlSystem that keeps one rule-order generator (skfuzzy rebuilds it on every access)."""

    @property
    def rules(self):
        gen = self.__dict__.get("_rule_gen")
        if gen is None:
            gen = RuleOrderGenerator(self)
            self.__dict__["_rule_gen"] = gen
        return gen


GA_GENES = {
    "thrust_near": 100.2699,
    "thrust_far": 205.215,
    "thrust_gain": 0.8553,
    "push_gain": 0.9742,
    "dodge_margin": 93.167,
    "dodge_tca": 1.4812,
    "safe_margin": 103.7357,
    "aim_gain": 1.1111,
    "fire_cone": 0.52,          # wider: shoot when roughly lined up
    "dodge_fire_cone": 0.70,    # keep firing while dodging/escaping
    "shield_safe": 1.15,        # only hold fire on shield if rock is actually close
    "esc_lam": 26.071,
    "esc_speed": 185.5096,
    "target_range": 280.0,      # farm farther local big rocks
    "mine_near": 120.3948,        # pack search radius (inside blast)
    "mine_count_need": 2.5011,    # min SIZE-1 rocks in the sector
    "mine_threshold": -0.0147,
    "mine_clear": 34.4657,
    "mine_sector_half": 0.4500,  # rad — debris fan half-width
    "mine_max_size2": 0.0,        # hard: never mine size-2 packs (they split → 3× size-1)
    "mine_max_big": 0.0,          # hard: no size≥3 in blast cone (splits multiply debris)
    "flee_time": 1.4337,
}


class TeamController(KesslerController):
    """v3: aggressive fire / soft-dodge + size-1 directional mines."""

    BULLET_SPEED = 800.0
    BLAST_RADIUS = 150.0
    DT = 1.0 / 30.0

    def __init__(self, genes: Optional[Dict[str, float]] = None) -> None:
        self.eval_frames = 0
        self.genes = dict(GA_GENES)
        if genes:
            self.genes.update(genes)

        self._build_aim_fis()
        self._build_dodge_fis()
        self._build_thrust_fis()
        self._build_mine_fis()

        self._aim_sim = ctrl.ControlSystemSimulation(self.aim_control, flush_after_run=1)
        self._dodge_sim = ctrl.ControlSystemSimulation(self.dodge_control, flush_after_run=1)
        self._thrust_sim = ctrl.ControlSystemSimulation(self.thrust_control, flush_after_run=1)
        self._mine_sim = ctrl.ControlSystemSimulation(self.mine_control, flush_after_run=1)

        self._flee_frames = 0
        self._dodging = False
        self._rear = False
        self._esc: Optional[Tuple[float, float]] = None
        self._esc_age = 0
        self._mine_away: Optional[Tuple[float, float]] = None  # flee opposite pack

    # ------------------------------------------------------------------ FIS
    def _build_aim_fis(self) -> None:
        """Scott Dick targeting tree (bullet_time x theta_delta -> turn, fire)."""
        bullet_time = ctrl.Antecedent(np.arange(0, 1.0, 0.002), "bullet_time")
        theta_delta = ctrl.Antecedent(np.arange(-math.pi / 30, math.pi / 30, 0.1), "theta_delta")
        ship_turn = ctrl.Consequent(np.arange(-180, 180, 1), "ship_turn")
        ship_fire = ctrl.Consequent(np.arange(-1, 1, 0.1), "ship_fire")

        bullet_time["S"] = fuzz.trimf(bullet_time.universe, [0, 0, 0.05])
        bullet_time["M"] = fuzz.trimf(bullet_time.universe, [0, 0.05, 0.1])
        bullet_time["L"] = fuzz.smf(bullet_time.universe, 0.0, 0.1)

        u = theta_delta.universe
        theta_delta["NL"] = fuzz.zmf(u, -math.pi / 30, -2 * math.pi / 90)
        theta_delta["NM"] = fuzz.trimf(u, [-math.pi / 30, -2 * math.pi / 90, -math.pi / 90])
        theta_delta["NS"] = fuzz.trimf(u, [-2 * math.pi / 90, -math.pi / 90, math.pi / 90])
        theta_delta["PS"] = fuzz.trimf(u, [-math.pi / 90, math.pi / 90, 2 * math.pi / 90])
        theta_delta["PM"] = fuzz.trimf(u, [math.pi / 90, 2 * math.pi / 90, math.pi / 30])
        theta_delta["PL"] = fuzz.smf(u, 2 * math.pi / 90, math.pi / 30)

        ship_turn["NL"] = fuzz.trimf(ship_turn.universe, [-180, -180, -120])
        ship_turn["NM"] = fuzz.trimf(ship_turn.universe, [-180, -120, -60])
        ship_turn["NS"] = fuzz.trimf(ship_turn.universe, [-120, -60, 60])
        ship_turn["PS"] = fuzz.trimf(ship_turn.universe, [-60, 60, 120])
        ship_turn["PM"] = fuzz.trimf(ship_turn.universe, [60, 120, 180])
        ship_turn["PL"] = fuzz.trimf(ship_turn.universe, [120, 180, 180])

        ship_fire["N"] = fuzz.trimf(ship_fire.universe, [-1, -1, 0.0])
        ship_fire["Y"] = fuzz.trimf(ship_fire.universe, [0.0, 1, 1])

        # (bullet_time set, theta set) -> (turn set, fire set)
        table = {
            ("L", "NL"): ("NL", "N"), ("L", "NM"): ("NM", "N"), ("L", "NS"): ("NS", "Y"),
            ("L", "PS"): ("PS", "Y"), ("L", "PM"): ("PM", "N"), ("L", "PL"): ("PL", "N"),
            ("M", "NL"): ("NL", "N"), ("M", "NM"): ("NM", "N"), ("M", "NS"): ("NS", "Y"),
            ("M", "PS"): ("PS", "Y"), ("M", "PM"): ("PM", "N"), ("M", "PL"): ("PL", "N"),
            ("S", "NL"): ("NL", "Y"), ("S", "NM"): ("NM", "Y"), ("S", "NS"): ("NS", "Y"),
            ("S", "PS"): ("PS", "Y"), ("S", "PM"): ("PM", "Y"), ("S", "PL"): ("PL", "Y"),
        }
        rules = [
            ctrl.Rule(bullet_time[b] & theta_delta[t], (ship_turn[tt], ship_fire[f]))
            for (b, t), (tt, f) in table.items()
        ]
        self.aim_control = _CachedControlSystem(rules)

    def _build_dodge_fis(self) -> None:
        """Escape FIS: threat severity x heading error to escape direction -> turn, push."""
        g = self.genes
        dm = g["dodge_margin"]
        sev = ctrl.Antecedent(np.arange(-80, 321, 1), "sev")
        err = ctrl.Antecedent(np.arange(-math.pi / 2, math.pi / 2 + 0.01, 0.02), "err")
        d_turn = ctrl.Consequent(np.arange(-180, 181, 1), "d_turn")
        push = ctrl.Consequent(np.arange(0, 481, 1), "push")

        sev["crit"] = fuzz.zmf(sev.universe, 0.25 * dm, 0.6 * dm)
        sev["close"] = fuzz.trimf(sev.universe, [0.2 * dm, 0.7 * dm, 1.4 * dm])
        sev["ok"] = fuzz.smf(sev.universe, 0.8 * dm, 1.6 * dm)

        e = err.universe
        err["NL"] = fuzz.zmf(e, -0.9, -0.35)
        err["NS"] = fuzz.trimf(e, [-0.9, -0.3, 0.0])
        err["Z"] = fuzz.trimf(e, [-0.12, 0.0, 0.12])
        err["PS"] = fuzz.trimf(e, [0.0, 0.3, 0.9])
        err["PL"] = fuzz.smf(e, 0.35, 0.9)

        d_turn["NL"] = fuzz.trimf(d_turn.universe, [-180, -180, -90])
        d_turn["NS"] = fuzz.trimf(d_turn.universe, [-150, -60, 0])
        d_turn["Z"] = fuzz.trimf(d_turn.universe, [-25, 0, 25])
        d_turn["PS"] = fuzz.trimf(d_turn.universe, [0, 60, 150])
        d_turn["PL"] = fuzz.trimf(d_turn.universe, [90, 180, 180])

        push["lo"] = fuzz.trimf(push.universe, [0, 0, 200])
        push["mid"] = fuzz.trimf(push.universe, [100, 260, 420])
        push["hi"] = fuzz.trimf(push.universe, [300, 480, 480])

        turn_of = {"NL": "NL", "NS": "NS", "Z": "Z", "PS": "PS", "PL": "PL"}
        rules = []
        for es, ts in turn_of.items():
            small = es in ("Z", "NS", "PS")
            rules.append(ctrl.Rule(sev["crit"] & err[es], (d_turn[ts], push["hi"])))
            rules.append(ctrl.Rule(sev["close"] & err[es], (d_turn[ts], push["hi"] if small else push["mid"])))
            rules.append(ctrl.Rule(sev["ok"] & err[es], (d_turn[ts], push["mid"] if small else push["lo"])))
        self.dodge_control = _CachedControlSystem(rules)

    def _build_thrust_fis(self) -> None:
        """Approach FIS: close distance when safe; reverse only if rock dead ahead and close."""
        g = self.genes
        near, far = g["thrust_near"], g["thrust_far"]
        mid = 0.5 * (near + far)
        tdist = ctrl.Antecedent(np.arange(0, 701, 1), "tdist")
        talign = ctrl.Antecedent(np.arange(0, math.pi + 0.01, 0.02), "talign")
        tsev = ctrl.Antecedent(np.arange(-80, 321, 1), "tsev")
        thrust = ctrl.Consequent(np.arange(-480, 481, 1), "thrust")

        tdist["near"] = fuzz.zmf(tdist.universe, near * 0.6, mid)
        tdist["mid"] = fuzz.trimf(tdist.universe, [near * 0.6, mid, far * 1.2])
        tdist["far"] = fuzz.smf(tdist.universe, mid, far * 1.2)

        talign["ahead"] = fuzz.zmf(talign.universe, 0.15, 0.7)
        talign["off"] = fuzz.smf(talign.universe, 0.4, 1.4)

        dm = g["dodge_margin"]
        tsev["bad"] = fuzz.zmf(tsev.universe, dm * 0.8, dm * 1.6)
        tsev["good"] = fuzz.smf(tsev.universe, dm * 1.0, dm * 2.2)

        thrust["rev"] = fuzz.trimf(thrust.universe, [-480, -300, -80])
        thrust["coast"] = fuzz.trimf(thrust.universe, [-100, 0, 100])
        thrust["slow"] = fuzz.trimf(thrust.universe, [40, 140, 240])
        thrust["fwd"] = fuzz.trimf(thrust.universe, [180, 360, 480])

        rules = [
            ctrl.Rule(tdist["far"] & talign["ahead"] & tsev["good"], thrust["fwd"]),
            ctrl.Rule(tdist["far"] & talign["off"] & tsev["good"], thrust["slow"]),
            ctrl.Rule(tdist["mid"] & talign["ahead"] & tsev["good"], thrust["slow"]),
            ctrl.Rule(tdist["mid"] & talign["off"] & tsev["good"], thrust["coast"]),
            ctrl.Rule(tdist["near"] & talign["ahead"] & tsev["bad"], thrust["rev"]),
            ctrl.Rule(tdist["near"] & talign["ahead"] & tsev["good"], thrust["coast"]),
            ctrl.Rule(tdist["near"] & talign["off"], thrust["coast"]),
            ctrl.Rule(tsev["bad"] & ~(tdist["near"] & talign["ahead"]), thrust["slow"]),
        ]
        self.thrust_control = _CachedControlSystem(rules)

    def _build_mine_fis(self) -> None:
        g = self.genes
        count = ctrl.Antecedent(np.arange(0, 11, 1), "count")
        dist = ctrl.Antecedent(np.arange(0, 201, 1), "dist")
        mine = ctrl.Consequent(np.arange(-1, 1.01, 0.1), "mine")

        need = g["mine_count_need"]
        count["few"] = fuzz.zmf(count.universe, max(0.5, need - 1.0), need)
        count["enough"] = fuzz.smf(count.universe, max(0.5, need - 1.0), need)

        near = g["mine_near"]
        dist["near"] = fuzz.zmf(dist.universe, near * 0.6, near * 1.15)
        dist["far"] = fuzz.smf(dist.universe, near * 0.8, near * 1.5)

        mine["N"] = fuzz.trimf(mine.universe, [-1, -1, 0])
        mine["Y"] = fuzz.trimf(mine.universe, [0, 1, 1])

        rules = [
            ctrl.Rule(count["enough"] & dist["near"], mine["Y"]),
            ctrl.Rule(count["few"], mine["N"]),
            ctrl.Rule(dist["far"], mine["N"]),
        ]
        self.mine_control = _CachedControlSystem(rules)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _wrap_angle(a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _aim(self, ship_state: Dict, aster: Dict) -> Tuple[float, bool, float, float]:
        """Dick intercept aim at an asteroid (raw coordinates, no wraparound chasing)."""
        sx, sy = ship_state["position"]
        ax, ay = aster["position"]
        avx, avy = aster["velocity"]
        dx, dy = ax - sx, ay - sy
        dist = math.hypot(dx, dy)

        ast_ship_theta = math.atan2(-dy, -dx)
        ast_dir = math.atan2(avy, avx)
        cos_t2 = math.cos(ast_ship_theta - ast_dir)
        avel = math.hypot(avx, avy)
        bs = self.BULLET_SPEED
        denom = avel ** 2 - bs ** 2
        det = max(0.0, (2 * dist * avel * cos_t2) ** 2 - 4 * denom * dist ** 2)
        root = math.sqrt(det)
        t1 = (2 * dist * avel * cos_t2 + root) / (2 * denom)
        t2 = (2 * dist * avel * cos_t2 - root) / (2 * denom)
        pos = [t for t in (t1, t2) if t >= 0]
        bullet_t = min(pos) if pos else max(t1, t2)
        bullet_t = float(np.clip(bullet_t, 0.0, 0.99))

        ix = ax + avx * (bullet_t + self.DT)
        iy = ay + avy * (bullet_t + self.DT)
        theta1 = math.atan2(iy - sy, ix - sx)
        shooting_theta = self._wrap_angle(theta1 - math.radians(ship_state["heading"]))
        td = float(np.clip(shooting_theta, -math.pi / 30 + 1e-6, math.pi / 30 - 1e-6))

        self._aim_sim.input["bullet_time"] = bullet_t
        self._aim_sim.input["theta_delta"] = td
        self._aim_sim.compute()
        turn = float(self._aim_sim.output["ship_turn"]) * self.genes["aim_gain"]
        fis_fire = bool(self._aim_sim.output["ship_fire"] >= 0)
        return float(np.clip(turn, -180, 180)), fis_fire, shooting_theta, dist

    def _pick_target(self, ship_state: Dict, asteroids) -> Optional[Dict]:
        """Nearest size>=3 within target_range, else nearest (raw coords)."""
        sx, sy = ship_state["position"]
        rng = self.genes["target_range"]
        best_big = None
        best_big_d = 1e18
        best_any = None
        best_any_d = 1e18
        for a in asteroids:
            d = math.hypot(a["position"][0] - sx, a["position"][1] - sy)
            if d < best_any_d:
                best_any, best_any_d = a, d
            if int(a["size"]) >= 3 and d < rng and d < best_big_d:
                best_big, best_big_d = a, d
        return best_big if best_big is not None else best_any

    def _best_escape(self, ship_state, px, py, avx, avy, rsum, is_mine, dist) -> Tuple[float, float]:
        """Choose the ship velocity direction that maximises predicted clearance."""
        g = self.genes
        keep = dist < 450.0
        if not np.any(keep):
            return 0.0, 0.0
        px, py, avx, avy = px[keep], py[keep], avx[keep], avy[keep]
        rsum, is_mine = rsum[keep], is_mine[keep]
        K = 24
        ang = np.arange(K) * (2.0 * math.pi / K)
        dx, dy = np.cos(ang), np.sin(ang)
        spd_assume = g["esc_speed"]
        wx = avx[:, None] - spd_assume * dx[None, :]
        wy = avy[:, None] - spd_assume * dy[None, :]
        ww = wx * wx + wy * wy + 1e-9
        Th = max(g["dodge_tca"], 1.2)
        tc_raw = -(px[:, None] * wx + py[:, None] * wy) / ww
        tc = np.clip(tc_raw, 0.0, Th)
        clr = np.hypot(px[:, None] + wx * tc, py[:, None] + wy * tc) - rsum[:, None]
        val = clr + 25.0 * tc
        if np.any(is_mine):
            clr_end = np.hypot(px[:, None] + wx * 1.0, py[:, None] + wy * 1.0) - rsum[:, None]
            val = np.where(is_mine[:, None], clr_end, val)
        score = np.minimum(np.min(val, axis=0), 250.0)

        heading = math.radians(ship_state["heading"])
        sspd = float(ship_state["speed"])
        spd = abs(sspd)
        lam = g["esc_lam"] if spd >= 60.0 else 0.45 * g["esc_lam"]
        df = np.abs((ang - heading + math.pi) % (2 * math.pi) - math.pi)
        dr = np.abs((ang - heading) % (2 * math.pi) - math.pi)
        turn_cost = np.minimum(df, dr)  # ship may thrust forward or in reverse
        score = score - lam * turn_cost
        if self._esc is not None:
            prev = math.atan2(self._esc[1], self._esc[0])
            dp = np.abs((ang - prev + math.pi) % (2 * math.pi) - math.pi)
            score = score + np.where(dp < 0.3, 12.0, 0.0)
        k = int(np.argmax(score))
        return float(dx[k]), float(dy[k])

    def _threat_field(self, ship_state: Dict, game_state: Dict):
        """Closest-approach threat analysis on the wrapped map.

        Returns (severity, escape_vector, min_clear, n_small_near, closest_small)
        severity is an effective safety margin in metres (small = dangerous).
        """
        g = self.genes
        mw, mh = game_state["map_size"]
        sx, sy = ship_state["position"]
        svx, svy = ship_state["velocity"]
        ship_r = float(ship_state["radius"])
        T = g["dodge_tca"]
        safe = g["safe_margin"]

        rocks = game_state["asteroids"]
        n = len(rocks)
        if n:
            P = np.array([a["position"] for a in rocks], dtype=float)
            V = np.array([a["velocity"] for a in rocks], dtype=float)
            R = np.array([a["radius"] for a in rocks], dtype=float)
            S = np.array([a["size"] for a in rocks], dtype=int)
            px = (P[:, 0] - sx + mw / 2.0) % mw - mw / 2.0
            py = (P[:, 1] - sy + mh / 2.0) % mh - mh / 2.0
            vx = V[:, 0] - svx
            vy = V[:, 1] - svy
        else:
            px = py = vx = vy = np.zeros(0)
            R = np.zeros(0)
            S = np.zeros(0, dtype=int)

        # static pseudo-rocks for armed mines (blast zone)
        mines = game_state["mines"]
        if mines:
            mpx, mpy, mR = [], [], []
            for m in mines:
                mpx.append((m["position"][0] - sx + mw / 2.0) % mw - mw / 2.0)
                mpy.append((m["position"][1] - sy + mh / 2.0) % mh - mh / 2.0)
                mR.append(self.BLAST_RADIUS + 12.0)
            mpx = np.array(mpx)
            mpy = np.array(mpy)
            mR = np.array(mR)
            # mine seen from ship: relative velocity = -ship velocity
            px = np.concatenate([px, mpx])
            py = np.concatenate([py, mpy])
            vx = np.concatenate([vx, np.full(len(mpx), 0.0) - svx])
            vy = np.concatenate([vy, np.full(len(mpx), 0.0) - svy])
            R = np.concatenate([R, mR])
            S = np.concatenate([S, np.full(len(mpx), 9, dtype=int)])

        if len(px) == 0:
            return 400.0, (0.0, 0.0), 400.0, 0, 200.0

        rsum = R + ship_r
        dist = np.hypot(px, py)
        c0 = dist - rsum
        vv = vx * vx + vy * vy + 1e-9
        tca_raw = -(px * vx + py * vy) / vv
        tca = np.clip(tca_raw, 0.0, T)
        mx = px + vx * tca
        my = py + vy * tca
        margin = np.hypot(mx, my) - rsum
        # receding rocks that are not yet hitting: discount
        receding = tca_raw <= 0.0
        margin = np.where(receding, c0 + 35.0, margin)
        eff = margin + 25.0 * tca
        # current overlap / very near is always severe
        eff = np.minimum(eff, c0 + 45.0)
        is_mine = S == 9
        # mines only matter while we are near their blast zone (current clearance)
        eff = np.where(is_mine, c0 - 5.0, eff)

        severity = float(np.min(eff))

        # escape direction: best of K candidate velocity directions (closest-approach clearance)
        ex = ey = 0.0
        if severity < safe or bool(np.any(is_mine)):
            ex, ey = self._best_escape(
                ship_state, px, py, vx + svx, vy + svy, rsum, is_mine, dist
            )

        # cluster stats for mines (size<=2 real rocks)
        small = (S <= 2) & (~is_mine)
        if np.any(small):
            ds = dist[small]
            near_r = g["mine_near"]
            n_near = int(np.sum(ds <= near_r))
            closest = float(np.min(ds))
        else:
            n_near, closest = 0, 200.0

        return severity, (ex, ey), float(np.min(c0[~is_mine])) if np.any(~is_mine) else 400.0, n_near, closest

    def _sector_pack(self, ship_state: Dict, game_state: Dict):
        """Best mineable debris fan: SIZE-1 heavy, not size-2 (those split → more tiny rocks).

        Size ladder: 4→3, 3→2, 2→1, 1 destroyed. Mining size-2 multiplies size-1s.
        Mining size-1 clears them. Reject packs with too many size-2 or big rocks in blast.

        Returns (n_size1, mean_dist, pack_bearing, n_size2, n_big) or None.
        """
        g = self.genes
        mw, mh = game_state["map_size"]
        sx, sy = ship_state["position"]
        near = float(g["mine_near"])
        half = float(g["mine_sector_half"])
        blast = self.BLAST_RADIUS + float(ship_state["radius"])
        max_s2 = int(round(g.get("mine_max_size2", 0.0)))
        max_big = int(round(g.get("mine_max_big", 0.0)))

        size1 = []  # (dx, dy, d)
        size2 = []
        bigs = []
        for a in game_state["asteroids"]:
            dx = (a["position"][0] - sx + mw / 2.0) % mw - mw / 2.0
            dy = (a["position"][1] - sy + mh / 2.0) % mh - mh / 2.0
            d = math.hypot(dx, dy)
            if d < 1e-6 or d > max(near, blast):
                continue
            size = int(a["size"])
            if size == 1 and d <= near:
                size1.append((dx, dy, d))
            elif size == 2 and d <= near:
                size2.append((dx, dy, d))
            elif size >= 3 and d <= blast:
                bigs.append((dx, dy, d))

        if len(size1) < 2:
            return None

        best = None
        for dx0, dy0, _d0 in size1:
            bearing = math.atan2(dy0, dx0)
            cone1 = [
                (dx, dy, d)
                for dx, dy, d in size1
                if abs(self._wrap_angle(math.atan2(dy, dx) - bearing)) <= half
            ]
            n1 = len(cone1)
            if n1 < 2:
                continue
            n2 = sum(
                1
                for dx, dy, _d in size2
                if abs(self._wrap_angle(math.atan2(dy, dx) - bearing)) <= half
            )
            n_big = sum(
                1
                for dx, dy, _d in bigs
                if abs(self._wrap_angle(math.atan2(dy, dx) - bearing)) <= half + 0.2
            )
            # Hard filters: don't mine size-2 packs / big-rock blast zones
            if n2 > max_s2 or n_big > max_big:
                continue

            mean_d = sum(t[2] for t in cone1) / n1
            # Score: many size-1, close, penalize any size-2 that slipped through
            score = n1 * 50.0 - mean_d - n2 * 80.0 - n_big * 120.0
            if best is None or score > best[0]:
                ux = sum(t[0] / t[2] for t in cone1)
                uy = sum(t[1] / t[2] for t in cone1)
                pack_b = math.atan2(uy, ux) if (ux * ux + uy * uy) > 1e-9 else bearing
                best = (score, n1, mean_d, pack_b, n2, n_big)

        if best is None:
            return None
        _, n1, mean_d, pack_b, n2, n_big = best
        return n1, mean_d, pack_b, n2, n_big

    # ----------------------------------------------------------------- main
    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        g = self.genes
        self.eval_frames += 1
        asteroids = game_state["asteroids"]
        if not asteroids:
            return 0.0, 0.0, False, False

        heading = math.radians(ship_state["heading"])
        respawn_left = float(ship_state["respawn_time_left"])
        invulnerable = respawn_left > 0.0  # firing / mining cancels respawn invulnerability

        severity, (ex, ey), min_clear, n_near, closest = self._threat_field(ship_state, game_state)

        target = self._pick_target(ship_state, asteroids)
        aim_turn, fis_fire, shoot_theta, t_dist = self._aim(ship_state, target)
        cone = g["fire_cone"]
        # Aggressive: FIS yes OR within fire cone (do not wait for perfect aim)
        fire = fis_fire or abs(shoot_theta) <= cone

        dm = g["dodge_margin"]
        # dodge hysteresis
        if self._dodging:
            self._dodging = severity < dm * 1.15
        else:
            self._dodging = severity < dm

        can_mine = bool(ship_state["can_deploy_mine"]) and int(ship_state["mines_remaining"]) != 0
        mines_active = len(game_state["mines"]) > 0

        # ---- mine: SIZE-1 pack in one direction only (size-2 would multiply into more 1s)
        drop_mine = False
        if can_mine and not mines_active and self._flee_frames == 0 and not invulnerable:
            if min_clear > g["mine_clear"] and severity > dm * 0.55:
                pack = self._sector_pack(ship_state, game_state)
                if pack is not None:
                    n1, mean_d, pack_b, n2, n_big = pack
                    need = max(2, int(round(g["mine_count_need"])))
                    self._mine_sim.input["count"] = float(np.clip(n1, 0, 10))
                    self._mine_sim.input["dist"] = float(np.clip(mean_d, 0, 200))
                    self._mine_sim.compute()
                    if (
                        n1 >= need
                        and n2 <= int(round(g.get("mine_max_size2", 0.0)))
                        and n_big <= int(round(g.get("mine_max_big", 0.0)))
                        and self._mine_sim.output["mine"] + g["mine_threshold"] >= 0
                    ):
                        drop_mine = True
                        self._mine_away = (-math.cos(pack_b), -math.sin(pack_b))
                        extra = 0.35 * n2 + 0.5 * n_big
                        self._flee_frames = int(round((g["flee_time"] + extra) * 30))
        if drop_mine:
            pass
        elif self._flee_frames > 0:
            self._flee_frames -= 1
            if self._flee_frames <= 0:
                self._mine_away = None

        fleeing_mine = self._flee_frames > 0 or mines_active

        if fleeing_mine and self._mine_away is not None and not self._dodging:
            fx, fy = self._mine_away
            if math.hypot(ex, ey) > 1e-6:
                w = 0.35 if severity < dm else 0.15
                bx = (1.0 - w) * fx + w * ex
                by = (1.0 - w) * fy + w * ey
                nrm = math.hypot(bx, by) + 1e-9
                ex, ey = bx / nrm, by / nrm
            else:
                ex, ey = fx, fy

        # Hard dodge when close to impact; soft dodge = keep aiming while threat is mild
        critical = severity < dm * 0.72
        self._esc = (ex, ey) if math.hypot(ex, ey) > 1e-6 else None
        egood = math.hypot(ex, ey) > 1e-6
        wide = max(cone, g["dodge_fire_cone"])

        if egood and (fleeing_mine or (self._dodging and critical)):
            # Hard escape: still shoot if roughly on target
            ang = math.atan2(ey, ex)
            rel = self._wrap_angle(ang - heading)
            hi = math.pi / 2 + 0.15
            lo = math.pi / 2 - 0.15
            spd = float(ship_state["speed"])
            if fleeing_mine and not critical:
                hi, lo = 2.4, 2.2
            elif spd > 60.0:
                hi, lo = 2.0, 1.8
            elif spd < -60.0:
                hi, lo = 1.3, 1.1
            if abs(rel) > hi:
                self._rear = True
            elif abs(rel) < lo:
                self._rear = False
            if self._rear:
                rel = self._wrap_angle(rel - math.copysign(math.pi, rel))
            self._dodge_sim.input["sev"] = float(np.clip(severity, -80, 320))
            self._dodge_sim.input["err"] = float(np.clip(rel, -math.pi / 2, math.pi / 2))
            self._dodge_sim.compute()
            turn_rate = float(self._dodge_sim.output["d_turn"])
            push = float(self._dodge_sim.output["push"]) * g["push_gain"]
            thrust = -push if self._rear else push
            fire = fis_fire or abs(shoot_theta) <= wide
        elif egood and self._dodging and not critical:
            # Soft dodge: keep aiming/firing, nudge thrust along escape
            turn_rate = aim_turn
            ang = math.atan2(ey, ex)
            align_esc = abs(self._wrap_angle(ang - heading))
            if align_esc < 1.2:
                thrust = max(280.0, float(self.genes["thrust_gain"]) * 320.0)
            else:
                ahead = abs(shoot_theta)
                self._thrust_sim.input["tdist"] = float(np.clip(t_dist, 0, 700))
                self._thrust_sim.input["talign"] = float(np.clip(ahead, 0, math.pi))
                self._thrust_sim.input["tsev"] = float(np.clip(severity, -80, 320))
                self._thrust_sim.compute()
                thrust = float(self._thrust_sim.output["thrust"]) * g["thrust_gain"]
            fire = fis_fire or abs(shoot_theta) <= wide
        else:
            ahead = abs(shoot_theta)
            self._thrust_sim.input["tdist"] = float(np.clip(t_dist, 0, 700))
            self._thrust_sim.input["talign"] = float(np.clip(ahead, 0, math.pi))
            self._thrust_sim.input["tsev"] = float(np.clip(severity, -80, 320))
            self._thrust_sim.compute()
            thrust = float(self._thrust_sim.output["thrust"]) * g["thrust_gain"]
            # Close the gap when safe and lined up
            if severity > dm * 1.05 and ahead < 0.45 and t_dist > 90.0:
                thrust = max(thrust, 300.0 * g["thrust_gain"])
            turn_rate = aim_turn
            fire = fis_fire or abs(shoot_theta) <= cone

        # Shield: hold fire only when a rock is nearby enough to matter
        if invulnerable and severity < dm * g["shield_safe"]:
            fire = False
        thrust = float(np.clip(thrust, -480.0, 480.0))
        turn_rate = float(np.clip(turn_rate, -180.0, 180.0))
        return thrust, turn_rate, bool(fire), bool(drop_mine)

    @property
    def name(self) -> str:
        return "Group9v3"
