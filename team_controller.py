# ECE 449 Intelligent Systems Engineering — Group Project Controller
# Single-file genetic-fuzzy Kessler agent (v2.4.0)
#
# Structure:
#   - Targeting/fire: Dr. Scott Dick fuzzy tree (closest-asteroid intercept)
#   - Thrust + mines: additional fuzzy systems
#   - GA_GENES: membership / threshold parameters tuned by genetic search

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from kesslergame import KesslerController


# ---------------------------------------------------------------------------
# GA-tuned parameters (baked in after genetic search). Safe defaults included.
# Genes scale crisp thresholds / output gains used by the fuzzy trees.
# ---------------------------------------------------------------------------
GA_GENES = {
    "thrust_near": 90.0,      # dist (m) treated as "near" for thrust FIS
    "thrust_far": 280.0,      # dist (m) treated as "far"
    "thrust_gain": 1.0,       # multiplies fuzzy thrust output
    "mine_near": 140.0,       # cluster radius for mining (blast is 150m)
    "mine_count_need": 3.0,   # ~how many neighbors before mining is favored
    "mine_threshold": 0.05,   # bias on mine FIS output (>=0 => drop)
    "dodge_dist": 100.0,      # below this, prefer dodge turn over aim turn
}


class TeamController(KesslerController):
    """Declarative fuzzy controller for thrust, turn_rate, fire, drop_mine."""

    BULLET_SPEED = 800.0

    def __init__(self, genes: Dict[str, float] | None = None) -> None:
        self.eval_frames = 0
        self.genes = dict(GA_GENES)
        if genes:
            self.genes.update(genes)

        self._build_targeting_fis()
        self._build_thrust_fis()
        self._build_mine_fis()

        # Reuse sims (creating per-frame is slow)
        self._aim_sim = ctrl.ControlSystemSimulation(self.targeting_control, flush_after_run=1)
        self._thrust_sim = ctrl.ControlSystemSimulation(self.thrust_control, flush_after_run=1)
        self._mine_sim = ctrl.ControlSystemSimulation(self.mine_control, flush_after_run=1)

        # Brief flee window after dropping a mine (fuse is 3s, blast 150m)
        self._flee_frames = 0

    # ========================= Fuzzy systems =========================
    def _build_targeting_fis(self) -> None:
        """Scott Dick targeting tree → ship_turn, ship_fire."""
        bullet_time = ctrl.Antecedent(np.arange(0, 1.0, 0.002), "bullet_time")
        theta_delta = ctrl.Antecedent(np.arange(-math.pi / 30, math.pi / 30, 0.1), "theta_delta")
        ship_turn = ctrl.Consequent(np.arange(-180, 180, 1), "ship_turn")
        ship_fire = ctrl.Consequent(np.arange(-1, 1, 0.1), "ship_fire")

        bullet_time["S"] = fuzz.trimf(bullet_time.universe, [0, 0, 0.05])
        bullet_time["M"] = fuzz.trimf(bullet_time.universe, [0, 0.05, 0.1])
        bullet_time["L"] = fuzz.smf(bullet_time.universe, 0.0, 0.1)

        theta_delta["NL"] = fuzz.zmf(theta_delta.universe, -math.pi / 30, -2 * math.pi / 90)
        theta_delta["NM"] = fuzz.trimf(
            theta_delta.universe, [-math.pi / 30, -2 * math.pi / 90, -math.pi / 90]
        )
        theta_delta["NS"] = fuzz.trimf(
            theta_delta.universe, [-2 * math.pi / 90, -math.pi / 90, math.pi / 90]
        )
        theta_delta["PS"] = fuzz.trimf(
            theta_delta.universe, [-math.pi / 90, math.pi / 90, 2 * math.pi / 90]
        )
        theta_delta["PM"] = fuzz.trimf(
            theta_delta.universe, [math.pi / 90, 2 * math.pi / 90, math.pi / 30]
        )
        theta_delta["PL"] = fuzz.smf(theta_delta.universe, 2 * math.pi / 90, math.pi / 30)

        ship_turn["NL"] = fuzz.trimf(ship_turn.universe, [-180, -180, -120])
        ship_turn["NM"] = fuzz.trimf(ship_turn.universe, [-180, -120, -60])
        ship_turn["NS"] = fuzz.trimf(ship_turn.universe, [-120, -60, 60])
        ship_turn["PS"] = fuzz.trimf(ship_turn.universe, [-60, 60, 120])
        ship_turn["PM"] = fuzz.trimf(ship_turn.universe, [60, 120, 180])
        ship_turn["PL"] = fuzz.trimf(ship_turn.universe, [120, 180, 180])

        ship_fire["N"] = fuzz.trimf(ship_fire.universe, [-1, -1, 0.0])
        ship_fire["Y"] = fuzz.trimf(ship_fire.universe, [0.0, 1, 1])

        rules = [
            ctrl.Rule(bullet_time["L"] & theta_delta["NL"], (ship_turn["NL"], ship_fire["N"])),
            ctrl.Rule(bullet_time["L"] & theta_delta["NM"], (ship_turn["NM"], ship_fire["N"])),
            ctrl.Rule(bullet_time["L"] & theta_delta["NS"], (ship_turn["NS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["L"] & theta_delta["PS"], (ship_turn["PS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["L"] & theta_delta["PM"], (ship_turn["PM"], ship_fire["N"])),
            ctrl.Rule(bullet_time["L"] & theta_delta["PL"], (ship_turn["PL"], ship_fire["N"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["NL"], (ship_turn["NL"], ship_fire["N"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["NM"], (ship_turn["NM"], ship_fire["N"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["NS"], (ship_turn["NS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["PS"], (ship_turn["PS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["PM"], (ship_turn["PM"], ship_fire["N"])),
            ctrl.Rule(bullet_time["M"] & theta_delta["PL"], (ship_turn["PL"], ship_fire["N"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["NL"], (ship_turn["NL"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["NM"], (ship_turn["NM"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["NS"], (ship_turn["NS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["PS"], (ship_turn["PS"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["PM"], (ship_turn["PM"], ship_fire["Y"])),
            ctrl.Rule(bullet_time["S"] & theta_delta["PL"], (ship_turn["PL"], ship_fire["Y"])),
        ]
        self.targeting_control = ctrl.ControlSystem(rules)

    def _build_thrust_fis(self) -> None:
        """Distance + heading error → thrust (and optional dodge turn)."""
        dist = ctrl.Antecedent(np.arange(0, 501, 1), "dist")
        align = ctrl.Antecedent(np.arange(-math.pi, math.pi, 0.05), "align")
        thrust = ctrl.Consequent(np.arange(-480, 481, 1), "thrust")
        dodge_turn = ctrl.Consequent(np.arange(-180, 181, 1), "dodge_turn")

        near = self.genes["thrust_near"]
        far = self.genes["thrust_far"]
        mid = 0.5 * (near + far)

        dist["near"] = fuzz.zmf(dist.universe, near * 0.5, mid)
        dist["mid"] = fuzz.trimf(dist.universe, [near * 0.6, mid, far])
        dist["far"] = fuzz.smf(dist.universe, mid, far)

        align["left"] = fuzz.zmf(align.universe, -math.pi, -0.4)
        align["ahead"] = fuzz.trimf(align.universe, [-0.7, 0.0, 0.7])
        align["right"] = fuzz.smf(align.universe, 0.4, math.pi)

        thrust["reverse"] = fuzz.trimf(thrust.universe, [-480, -480, -80])
        thrust["coast"] = fuzz.trimf(thrust.universe, [-100, 0, 100])
        thrust["forward"] = fuzz.trimf(thrust.universe, [80, 280, 480])

        dodge_turn["L"] = fuzz.trimf(dodge_turn.universe, [-180, -180, -40])
        dodge_turn["Z"] = fuzz.trimf(dodge_turn.universe, [-50, 0, 50])
        dodge_turn["R"] = fuzz.trimf(dodge_turn.universe, [40, 180, 180])

        rules = [
            # Too close → back off / turn away
            ctrl.Rule(dist["near"] & align["ahead"], (thrust["reverse"], dodge_turn["L"])),
            ctrl.Rule(dist["near"] & align["left"], (thrust["forward"], dodge_turn["R"])),
            ctrl.Rule(dist["near"] & align["right"], (thrust["forward"], dodge_turn["L"])),
            # Medium → gentle chase
            ctrl.Rule(dist["mid"] & align["ahead"], (thrust["forward"], dodge_turn["Z"])),
            ctrl.Rule(dist["mid"] & align["left"], (thrust["coast"], dodge_turn["L"])),
            ctrl.Rule(dist["mid"] & align["right"], (thrust["coast"], dodge_turn["R"])),
            # Far → close distance
            ctrl.Rule(dist["far"] & align["ahead"], (thrust["forward"], dodge_turn["Z"])),
            ctrl.Rule(dist["far"] & align["left"], (thrust["forward"], dodge_turn["L"])),
            ctrl.Rule(dist["far"] & align["right"], (thrust["forward"], dodge_turn["R"])),
        ]
        self.thrust_control = ctrl.ControlSystem(rules)

    def _build_mine_fis(self) -> None:
        """Nearby asteroid count + distance → drop_mine."""
        count = ctrl.Antecedent(np.arange(0, 11, 1), "count")
        dist = ctrl.Antecedent(np.arange(0, 201, 1), "dist")
        mine = ctrl.Consequent(np.arange(-1, 1.01, 0.1), "mine")

        need = self.genes["mine_count_need"]
        count["few"] = fuzz.trimf(count.universe, [0, 0, max(2.0, need - 0.5)])
        count["some"] = fuzz.trimf(count.universe, [1, need, need + 2])
        count["many"] = fuzz.smf(count.universe, need - 0.5, need + 2)

        near = self.genes["mine_near"]
        dist["near"] = fuzz.zmf(dist.universe, near * 0.4, near)
        dist["far"] = fuzz.smf(dist.universe, near * 0.7, min(200.0, near * 1.4))

        mine["N"] = fuzz.trimf(mine.universe, [-1, -1, 0])
        mine["Y"] = fuzz.trimf(mine.universe, [0, 1, 1])

        rules = [
            ctrl.Rule(count["many"] & dist["near"], mine["Y"]),
            ctrl.Rule(count["some"] & dist["near"], mine["Y"]),
            ctrl.Rule(count["few"], mine["N"]),
            ctrl.Rule(dist["far"], mine["N"]),
        ]
        self.mine_control = ctrl.ControlSystem(rules)

    # ========================= Helpers =========================
    @staticmethod
    def _wrap_delta(dx: float, width: float) -> float:
        return (dx + width / 2.0) % width - width / 2.0

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _asteroid_features(self, ship_x, ship_y, ship_vx, ship_vy, ship_r, a, map_size):
        """Wraparound geometry + size/speed features for one asteroid."""
        mw, mh = map_size
        dx = self._wrap_delta(a["position"][0] - ship_x, mw)  # ship → aster
        dy = self._wrap_delta(a["position"][1] - ship_y, mh)
        dist = math.hypot(dx, dy)
        rad = float(a["radius"])
        size = int(a["size"])
        avx, avy = a["velocity"]
        speed = math.hypot(avx, avy)
        # Closing speed of asteroid toward ship ( >0 means approaching )
        if dist > 1e-6:
            closing = -((dx * (avx - ship_vx) + dy * (avy - ship_vy)) / dist)
        else:
            closing = 0.0
        clearance = dist - ship_r - rad
        # Kessler: size 4 → 3 kids; size 3/2 kids are fast; size 1 is small & quick
        # Danger weight: medium-fast rocks (2–3) near you are deadliest
        if size >= 3:
            danger_w = 1.15 + 0.15 * (size - 3)
        elif size == 2:
            danger_w = 1.55  # post-split mediums are fast
        else:
            danger_w = 1.35  # tiny but zippy
        return {
            "a": a,
            "dist": dist,
            "dx": dx,
            "dy": dy,
            "size": size,
            "rad": rad,
            "speed": speed,
            "closing": closing,
            "clearance": clearance,
            "danger_w": danger_w,
        }

    def _select_targets(self, ship_state, asteroids, map_size):
        """
        Pick:
          - threat: asteroid for dodging (imminent collision)
          - shoot: asteroid to aim at (competition priority)
        Priority:
          1) Kill immediate threats (esp. fast size 1–2 debris)
          2) Else break big size 3–4 when safe (each hit splits into 3 → more score)
          3) Clean up leftover small rocks
        """
        ship_x, ship_y = ship_state["position"]
        ship_vx, ship_vy = ship_state["velocity"]
        ship_r = float(ship_state["radius"])
        feats = [
            self._asteroid_features(ship_x, ship_y, ship_vx, ship_vy, ship_r, a, map_size)
            for a in asteroids
        ]
        if not feats:
            return None, None

        def threat_key(f):
            # Lower = more urgent to dodge
            ttc = f["clearance"] / max(f["closing"], 1.0) if f["closing"] > 1.0 else 99.0
            return (f["clearance"] / f["danger_w"], ttc, f["dist"])

        threat = min(feats, key=threat_key)

        # Only treat as "must shoot now" when truly about to hit us
        panic = threat["clearance"] < 70.0 or (
            threat["closing"] > 40.0 and threat["clearance"] < 110.0
        )

        if panic:
            shoot = threat
        else:
            # Competition farming: break big rocks (size 4→3 kids, size 3→3 kids)
            # when safe; otherwise clean nearest target
            def farm_key(f):
                # Prefer size 4, then 3, then nearer; mild penalty if very far
                return (-f["size"], f["dist"])

            shoot = min(feats, key=farm_key)
        return threat, shoot

    def _neighbor_stats(self, ship_x, ship_y, asteroids, map_size, radius: float):
        """Count nearby *small/fast* debris (size <= 2) for mine decisions."""
        mw, mh = map_size
        dists = []
        for a in asteroids:
            if int(a["size"]) > 2:
                continue
            dx = self._wrap_delta(a["position"][0] - ship_x, mw)
            dy = self._wrap_delta(a["position"][1] - ship_y, mh)
            d = math.hypot(dx, dy)
            if d <= radius:
                dists.append(d)
        if not dists:
            return 0, 200.0
        return len(dists), float(sum(dists) / len(dists))

    def _aim(self, ship_state, aster, dist: float, dx: float, dy: float) -> Tuple[float, bool]:
        """Dick-style intercept aim/fire, wrap-aware direction ship→asteroid = (dx,dy)."""
        ship_x, ship_y = ship_state["position"]
        avx, avy = aster["velocity"]

        # Vector asteroid → ship for Dick law-of-cosines setup
        asteroid_ship_x = -dx
        asteroid_ship_y = -dy
        asteroid_ship_theta = math.atan2(asteroid_ship_y, asteroid_ship_x)
        asteroid_direction = math.atan2(avy, avx)
        my_theta2 = asteroid_ship_theta - asteroid_direction
        cos_my_theta2 = math.cos(my_theta2)
        asteroid_vel = math.hypot(avx, avy)
        bullet_speed = self.BULLET_SPEED

        denom = asteroid_vel**2 - bullet_speed**2
        if abs(denom) < 1e-6:
            bullet_t = dist / bullet_speed
        else:
            det = (-2 * dist * asteroid_vel * cos_my_theta2) ** 2 - 4 * denom * (dist**2)
            det = max(0.0, det)
            root = math.sqrt(det)
            t1 = (2 * dist * asteroid_vel * cos_my_theta2 + root) / (2 * denom)
            t2 = (2 * dist * asteroid_vel * cos_my_theta2 - root) / (2 * denom)
            pos = [t for t in (t1, t2) if t >= 0]
            bullet_t = min(pos) if pos else max(t1, t2)

        bullet_t = float(np.clip(bullet_t, 0.0, 0.99))
        # Future offset from current ship using wrapped relative motion
        fdx = dx + avx * (bullet_t + 1.0 / 30.0)
        fdy = dy + avy * (bullet_t + 1.0 / 30.0)
        my_theta1 = math.atan2(fdy, fdx)
        shooting_theta = self._wrap_angle(my_theta1 - math.radians(ship_state["heading"]))
        td = float(np.clip(shooting_theta, -math.pi / 30 + 1e-6, math.pi / 30 - 1e-6))

        self._aim_sim.input["bullet_time"] = bullet_t
        self._aim_sim.input["theta_delta"] = td
        self._aim_sim.compute()
        turn = float(self._aim_sim.output["ship_turn"])
        fire = bool(self._aim_sim.output["ship_fire"] >= 0)
        return turn, fire

    # ========================= Main control =========================
    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        ship_x, ship_y = ship_state["position"]
        map_size = tuple(game_state["map_size"])
        asteroids = game_state["asteroids"]
        heading = math.radians(ship_state["heading"])

        if self._flee_frames > 0:
            self._flee_frames -= 1

        threat, shoot = self._select_targets(ship_state, asteroids, map_size)
        if threat is None or shoot is None:
            return 0.0, 0.0, False, False

        # Dodge relative to most dangerous rock; aim at shoot-priority target
        t_dist, t_dx, t_dy = threat["dist"], threat["dx"], threat["dy"]
        s_aster, s_dist, s_dx, s_dy = shoot["a"], shoot["dist"], shoot["dx"], shoot["dy"]

        threat_bearing = math.atan2(t_dy, t_dx)
        align = self._wrap_angle(threat_bearing - heading)

        # Size-aware dodge: evade fast post-split size-2 a bit earlier
        dodge_dist = self.genes["dodge_dist"]
        if threat["size"] == 2:
            dodge_dist += 25.0
        elif threat["size"] == 1:
            dodge_dist += 15.0

        # --- fuzzy thrust / dodge (keyed off threat) ---
        self._thrust_sim.input["dist"] = float(np.clip(t_dist, 0, 500))
        self._thrust_sim.input["align"] = float(np.clip(align, -math.pi + 1e-3, math.pi - 1e-3))
        self._thrust_sim.compute()
        thrust = float(self._thrust_sim.output["thrust"]) * self.genes["thrust_gain"]
        dodge_turn = float(self._thrust_sim.output["dodge_turn"])

        # --- fuzzy aim / fire at shoot target ---
        aim_turn, fire = self._aim(ship_state, s_aster, s_dist, s_dx, s_dy)

        # --- fuzzy mine on clusters of small/fast debris (size <= 2) ---
        n_near, mean_d = self._neighbor_stats(
            ship_x, ship_y, asteroids, map_size, self.genes["mine_near"]
        )
        drop_mine = False
        can_mine = bool(ship_state["can_deploy_mine"]) and int(ship_state["mines_remaining"]) != 0
        if can_mine and self._flee_frames == 0 and n_near >= 3:
            self._mine_sim.input["count"] = float(np.clip(n_near, 0, 10))
            self._mine_sim.input["dist"] = float(np.clip(mean_d, 0, 200))
            self._mine_sim.compute()
            if self._mine_sim.output["mine"] + self.genes["mine_threshold"] >= 0:
                drop_mine = True

        # --- combine ---
        # Keep firing whenever the aim FIS says so (score comes from hits)
        if drop_mine:
            self._flee_frames = int(1.0 * 30)
            turn_rate = dodge_turn
            thrust = -420.0 if abs(align) < 0.8 else 420.0
        elif self._flee_frames > 0:
            turn_rate = dodge_turn if threat["clearance"] < 60.0 else aim_turn
            thrust = max(abs(thrust), 360.0) * (1.0 if abs(align) >= 0.8 else -1.0)
        elif threat["clearance"] < 55.0 or (t_dist < dodge_dist * 0.75 and threat["closing"] > 25.0):
            # Hard dodge only when truly about to get hit
            turn_rate = dodge_turn
        else:
            turn_rate = aim_turn

        thrust = float(np.clip(thrust, -480, 480))
        self.eval_frames += 1
        return thrust, turn_rate, fire, drop_mine

    @property
    def name(self) -> str:
        return "TeamController"


# ---------------------------------------------------------------------------
# Optional local tools (not required for Canvas submission of this class):
#   python team_controller.py train
#   python team_controller.py eval
# ---------------------------------------------------------------------------
def _run_episode(controller, seed: int, time_limit: float = 45.0):
    from kesslergame import Scenario, TrainerEnvironment, GraphicsType

    scenario = Scenario(
        name=f"ep{seed}",
        num_asteroids=10,
        ship_states=[{"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3}],
        map_size=(1000, 800),
        time_limit=time_limit,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False,
        seed=seed,
    )
    game = TrainerEnvironment(
        settings={
            "graphics_type": GraphicsType.NoGraphics,
            "realtime_multiplier": 0,
            "frequency": 30,
            "perf_tracker": False,
        }
    )
    score, _ = game.run(scenario=scenario, controllers=[controller])
    t = score.teams[0]
    return t.asteroids_hit, t.accuracy, t.deaths, t.lives_remaining


def _fitness(hits, acc, deaths, lives) -> float:
    return hits * 10.0 - deaths * 180.0 + acc * 40.0 + lives * 30.0


def _train_ga(pop: int = 10, gens: int = 6, time_limit: float = 25.0) -> None:
    """Simple GA over GA_GENES ranges; prints best dict to paste into GA_GENES."""
    import copy
    import random

    ranges = {
        "thrust_near": (50, 140),
        "thrust_far": (180, 400),
        "thrust_gain": (0.6, 1.4),
        "mine_near": (80, 150),
        "mine_count_need": (2.0, 5.0),
        "mine_threshold": (-0.3, 0.3),
        "dodge_dist": (60, 160),
    }
    keys = list(ranges.keys())
    seeds = [11, 22]

    def rand_genes():
        g = {}
        for k, (lo, hi) in ranges.items():
            g[k] = random.uniform(lo, hi)
        return g

    def eval_genes(g):
        fits = []
        for s in seeds:
            hits, acc, deaths, lives = _run_episode(TeamController(genes=g), s, time_limit)
            fits.append(_fitness(hits, acc, deaths, lives))
        return float(sum(fits) / len(fits))

    population = [dict(GA_GENES)] + [rand_genes() for _ in range(pop - 1)]
    best_g, best_f = dict(GA_GENES), -1e9

    for gen in range(gens):
        scored = [(eval_genes(g), g) for g in population]
        scored.sort(key=lambda x: x[0], reverse=True)
        print(f"gen {gen+1}/{gens} best={scored[0][0]:.1f}")
        if scored[0][0] > best_f:
            best_f, best_g = scored[0][0], copy.deepcopy(scored[0][1])
        # next gen: elites + mutated children
        elites = [copy.deepcopy(g) for _, g in scored[:2]]
        children = []
        while len(elites) + len(children) < pop:
            p1 = scored[random.randrange(min(5, len(scored)))][1]
            p2 = scored[random.randrange(min(5, len(scored)))][1]
            child = {}
            for k in keys:
                child[k] = p1[k] if random.random() < 0.5 else p2[k]
                if random.random() < 0.3:
                    lo, hi = ranges[k]
                    child[k] = float(np.clip(child[k] + random.gauss(0, 0.08 * (hi - lo)), lo, hi))
            children.append(child)
        population = elites + children

    print("BEST FITNESS", best_f)
    print("Paste into GA_GENES =")
    print(best_g)


def _eval_vs_test(time_limit: float = 60.0) -> None:
    from test_controller import TestController

    seeds = [101, 202, 303, 404, 505]
    th = ta = td = 0
    hh = ha = hd = 0
    for s in seeds:
        h, a, d, _ = _run_episode(TeamController(), s, time_limit)
        h2, a2, d2, _ = _run_episode(TestController(), s, time_limit)
        print(
            f"seed {s}: team hits={h} acc={a:.10f} deaths={d} | "
            f"test hits={h2} acc={a2:.10f} deaths={d2}"
        )
        th += h
        ta += a
        td += d
        hh += h2
        ha += a2
        hd += d2
    print(f"\nTOTAL team hits={th} avg_acc={ta/5:.10f} deaths={td}")
    print(f"TOTAL test hits={hh} avg_acc={ha/5:.10f} deaths={hd}")
    # Tournament / full-credit rule: highest total asteroids hit; ties by avg accuracy
    if th > hh or (th == hh and ta > ha):
        print("RESULT: defeats test_controller (by total hits"
              + (", accuracy tie-break)" if th == hh else ")"))
    else:
        print("RESULT: does not defeat test_controller yet")


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "train":
        _train_ga()
    else:
        _eval_vs_test()
