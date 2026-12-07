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
#   Group9FuzzyController          — uses mines (the submitted controller)
#   Group9FuzzyControllerNoMines   — never drops mines (drop_mine rule base
#                                    still exists but is not consulted)

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from skfuzzy.control.controlsystem import RuleOrderGenerator
from kesslergame import KesslerController


class _CachedControlSystem(ctrl.ControlSystem):
    """skfuzzy rebuilds the rule-order graph on every access; cache it once (pure speed-up)."""

    @property
    def rules(self):
        rule_order = self.__dict__.get("_rule_order")
        if rule_order is None:
            rule_order = RuleOrderGenerator(self)
            self.__dict__["_rule_order"] = rule_order
        return rule_order


# Tunable parameters (membership-function breakpoints, weights). Values below
# were evolved by train_ga_group9_fuzzy.py (7 gens x 14 individuals x 8 fresh
# scenarios per gen) and train_ga_group9_fuzzy_mines.py (mine genes), and
# validated on 64 held-out head-to-head games. A GA can pass a dict with any
# subset of these keys to the constructor.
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


# Escape manoeuvres: heading changes (deg) tried with forward / reverse thrust.
ESCAPE_TURNS_FORWARD = (45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
ESCAPE_TURNS_REVERSE = (45.0, -45.0, 90.0, -90.0)

# Column layout of the asteroid array built every frame.
COL_X, COL_Y, COL_VX, COL_VY, COL_RADIUS, COL_SIZE = range(6)

# A manoeuvre is (thrust in m/s^2, heading change in radians).
Manoeuvre = Tuple[float, float]


def wrap_angle(angle):
    """Wrap an angle (radians, scalar or array) into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrap_offset(delta, map_length):
    """Shortest signed offset along one axis of the wrapping (toroidal) map."""
    return (delta + map_length / 2) % map_length - map_length / 2


class Group9FuzzyController(KesslerController):
    BULLET_SPEED = 800.0      # m/s
    BULLET_SPAWN_AHEAD = 20.0 # bullets spawn one ship radius ahead of the ship
    MAX_TURN_RATE = 180.0     # deg/s
    MAX_THRUST = 480.0        # m/s^2
    DRAG = 80.0               # m/s^2
    MAX_SPEED = 240.0         # m/s
    SHIP_RADIUS = 20.0        # m
    MINE_BLAST_RADIUS = 150.0 # m
    MINE_FUSE_TIME = 3.0      # s
    AIM_RULES_DT = 1.0 / 30.0 # frame time the aim rule base is written for

    def __init__(self, genes: Optional[Dict[str, float]] = None, use_mines: bool = True) -> None:
        self.eval_frames = 0
        self.use_mines = use_mines
        self.dt = self.AIM_RULES_DT  # updated from the game every frame
        self.genes = dict(DEFAULT_GENES)
        if genes:
            self.genes.update(genes)
        # keep membership breakpoints ordered whatever the GA proposes
        genes = self.genes
        genes["t_short"] = max(0.2, genes["t_short"])
        genes["t_safe"] = max(genes["t_safe"], genes["t_short"] + 0.3)
        genes["horizon"] = max(genes["horizon"], genes["t_safe"] + 0.2)
        genes["q_off"] = max(genes["q_off"], genes["q_on"] + 0.2)
        self._build_aim_fis()
        self._build_fire_fis()
        self._build_thrust_fis()
        self._build_escape_fis()
        self._build_mine_fis()
        self.previous_target_position: Optional[Tuple[float, float]] = None
        self.previous_escape_heading: Optional[float] = None

    # ================================================================ FIS
    def _build_aim_fis(self) -> None:
        """Heading error (deg) -> turn rate (deg/s).

        Input sets form a partition of unity and the output sets are narrow,
        equal-width blocks, so centroid defuzzification is an exact weighted
        average: the ship lands on the firing angle in one frame when the error
        is < 6 deg (180 deg/s * 1/30 s) and turns flat-out otherwise.
        """
        aim_error = ctrl.Antecedent(np.arange(-12.0, 12.001, 0.05), "aim_error")
        turn = ctrl.Consequent(np.arange(-200.0, 200.001, 1.0), "turn")
        set_centers = {"NL": -6.0, "NS": -3.0, "Z": 0.0, "PS": 3.0, "PL": 6.0}
        universe = aim_error.universe
        aim_error["NL"] = fuzz.trapmf(universe, [-12, -12, -6, -3])
        aim_error["NS"] = fuzz.trimf(universe, [-6, -3, 0])
        aim_error["Z"] = fuzz.trimf(universe, [-3, 0, 3])
        aim_error["PS"] = fuzz.trimf(universe, [0, 3, 6])
        aim_error["PL"] = fuzz.trapmf(universe, [3, 6, 12, 12])
        for label, error_deg in set_centers.items():
            turn_center = error_deg * 30.0  # deg/s that removes error_deg degrees in one frame
            turn[label] = fuzz.trapmf(turn.universe, [turn_center - 2, turn_center - 2,
                                                      turn_center + 2, turn_center + 2])
        rules = [ctrl.Rule(aim_error[label], turn[label]) for label in set_centers]
        self.aim_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_fire_fis(self) -> None:
        """(aim quality, time to impact) -> fire.

        aim_quality = |heading miss| / angular half-width of the target, for the
        bullet that would leave this frame. <1 means the bullet hits.
        """
        genes = self.genes
        aim_quality = ctrl.Antecedent(np.arange(0.0, 4.001, 0.01), "aim_quality")
        time_to_impact = ctrl.Antecedent(np.arange(0.0, 3.001, 0.01), "time_to_impact")
        fire = ctrl.Consequent(np.arange(-1.0, 1.001, 0.02), "fire")
        q_on, q_off = genes["q_on"], genes["q_off"]
        q_mid = 0.5 * (q_on + q_off)
        aim_quality["on"] = fuzz.trapmf(aim_quality.universe, [0, 0, q_on, q_mid])
        aim_quality["edge"] = fuzz.trimf(aim_quality.universe, [q_on, q_mid, q_off])
        aim_quality["off"] = fuzz.trapmf(aim_quality.universe, [q_mid, q_off, 4, 4])
        time_to_impact["short"] = fuzz.zmf(time_to_impact.universe, 0.4, 1.2)
        time_to_impact["long"] = fuzz.smf(time_to_impact.universe, 0.4, 1.2)
        fire["no"] = fuzz.trimf(fire.universe, [-1, -1, 0])
        fire["yes"] = fuzz.trimf(fire.universe, [0, 1, 1])
        rules = [
            ctrl.Rule(aim_quality["on"], fire["yes"]),                               # bullet will land -> shoot
            ctrl.Rule(aim_quality["edge"] & time_to_impact["short"], fire["yes"]),  # under threat: take the graze shot
            ctrl.Rule(aim_quality["edge"] & time_to_impact["long"], fire["no"]),    # calm: wait for the clean shot
            ctrl.Rule(aim_quality["off"], fire["no"]),                              # sure miss -> keep cooldown free
        ]
        self.fire_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_thrust_fis(self) -> None:
        """(T_stay, T_forward, T_reverse, T_forward - T_reverse, target distance) -> thrust.

        T_x = predicted time to first impact (s) if we hold that thrust.
        Preference order: stay and shoot > go forward > go backward.
        """
        genes = self.genes
        horizon = genes["horizon"]
        t_short, t_safe = genes["t_short"], genes["t_safe"]
        t_mid = 0.5 * (t_short + t_safe)
        time_universe = np.arange(0.0, horizon + 0.001, 0.01)
        t_stay = ctrl.Antecedent(time_universe, "t_stay")
        t_forward = ctrl.Antecedent(time_universe, "t_forward")
        t_reverse = ctrl.Antecedent(time_universe, "t_reverse")
        target_distance = ctrl.Antecedent(np.arange(0.0, 1200.001, 1.0), "target_distance")
        forward_advantage = ctrl.Antecedent(np.arange(-horizon, horizon + 0.001, 0.01),
                                            "forward_advantage")  # T_forward - T_reverse
        thrust = ctrl.Consequent(np.arange(-480.0, 480.001, 4.0), "thrust")
        for time_var in (t_stay, t_forward, t_reverse):
            time_var["short"] = fuzz.trapmf(time_var.universe, [0, 0, t_short, t_mid])
            time_var["mid"] = fuzz.trimf(time_var.universe, [t_short, t_mid, t_safe])
            time_var["safe"] = fuzz.trapmf(time_var.universe, [t_mid, t_safe, horizon, horizon])
        forward_advantage["reverse"] = fuzz.zmf(forward_advantage.universe, -0.4, 0.0)
        forward_advantage["even"] = fuzz.trimf(forward_advantage.universe, [-0.3, 0.0, 0.3])
        forward_advantage["forward"] = fuzz.smf(forward_advantage.universe, 0.0, 0.4)
        hunt_dist = genes["hunt_dist"]
        target_distance["near"] = fuzz.zmf(target_distance.universe, 0.7 * hunt_dist, hunt_dist)
        target_distance["far"] = fuzz.smf(target_distance.universe, 0.7 * hunt_dist, hunt_dist)
        hunt_thrust = genes["hunt_thrust"]
        thrust["reverse_hard"] = fuzz.trimf(thrust.universe, [-480, -480, -300])
        thrust["reverse_soft"] = fuzz.trimf(thrust.universe, [-400, -220, -40])
        thrust["zero"] = fuzz.trimf(thrust.universe, [-40, 0, 40])
        thrust["hunt"] = fuzz.trimf(thrust.universe, [hunt_thrust - 60, hunt_thrust, hunt_thrust + 60])
        thrust["forward_soft"] = fuzz.trimf(thrust.universe, [40, 220, 400])
        thrust["forward_hard"] = fuzz.trimf(thrust.universe, [300, 480, 480])
        stay, fwd, rev, adv = t_stay, t_forward, t_reverse, forward_advantage
        rules = [
            # calm: stay put and shoot; creep toward far targets if the way is clear
            ctrl.Rule(stay["safe"] & target_distance["near"], thrust["zero"]),
            ctrl.Rule(stay["safe"] & target_distance["far"] & fwd["safe"], thrust["hunt"]),
            ctrl.Rule(stay["safe"] & target_distance["far"] & ~fwd["safe"], thrust["zero"]),
        ]
        # Threatened (stay is short/mid). Forward is preferred; reverse only when
        # forward is not clean and the reverse path itself is clear of every
        # asteroid path; if neither is clean, take whichever buys more time.
        neither_clean = ~fwd["safe"] & ~rev["safe"]
        rules += [
            ctrl.Rule(stay["short"] & fwd["safe"], thrust["forward_hard"]),
            ctrl.Rule(stay["mid"] & fwd["safe"], thrust["forward_soft"]),
            ctrl.Rule(stay["short"] & ~fwd["safe"] & rev["safe"], thrust["reverse_hard"]),
            ctrl.Rule(stay["mid"] & ~fwd["safe"] & rev["safe"], thrust["reverse_soft"]),
            ctrl.Rule(stay["short"] & neither_clean & adv["forward"], thrust["forward_hard"]),
            ctrl.Rule(stay["short"] & neither_clean & adv["reverse"], thrust["reverse_hard"]),
            ctrl.Rule(stay["short"] & neither_clean & adv["even"], thrust["zero"]),
            ctrl.Rule(stay["mid"] & neither_clean & adv["forward"], thrust["forward_soft"]),
            ctrl.Rule(stay["mid"] & neither_clean & adv["reverse"], thrust["reverse_soft"]),
            ctrl.Rule(stay["mid"] & neither_clean & adv["even"], thrust["zero"]),
        ]
        self.thrust_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_escape_fis(self) -> None:
        """(best straight-line safety, safety gained by turning) -> escape weight."""
        genes = self.genes
        horizon = genes["horizon"]
        best_straight = ctrl.Antecedent(np.arange(0.0, horizon + 0.001, 0.01), "best_straight_time")
        turn_gain = ctrl.Antecedent(np.arange(-horizon, horizon + 0.001, 0.01), "turn_gain")
        escape = ctrl.Consequent(np.arange(0.0, 1.001, 0.02), "escape")
        t_short, t_safe = genes["t_short"], genes["t_safe"]
        best_straight["short"] = fuzz.zmf(best_straight.universe, t_short, t_safe)
        best_straight["safe"] = fuzz.smf(best_straight.universe, t_short, t_safe)
        gain_needed = genes["esc_gain"]
        turn_gain["none"] = fuzz.zmf(turn_gain.universe, 0.0, gain_needed)
        turn_gain["big"] = fuzz.smf(turn_gain.universe, 0.0, gain_needed)
        escape["keep_aiming"] = fuzz.trimf(escape.universe, [0, 0, 0.5])
        escape["turn_away"] = fuzz.trimf(escape.universe, [0.5, 1, 1])
        rules = [
            ctrl.Rule(best_straight["safe"], escape["keep_aiming"]),
            ctrl.Rule(turn_gain["none"], escape["keep_aiming"]),
            ctrl.Rule(best_straight["short"] & turn_gain["big"], escape["turn_away"]),
        ]
        self.escape_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _build_mine_fis(self) -> None:
        """(rocks in blast at detonation, escape safety, mean rock size) -> drop mine.

        Same idea as mineV2.py (count + size + distance), but the count is of
        rocks predicted to be inside the blast when the 3 s fuse ends, and an
        escape-safety input stops us from mining ourselves.
        """
        genes = self.genes
        horizon = genes["horizon"]
        rocks_in_blast = ctrl.Antecedent(np.arange(0.0, 15.001, 0.05), "rocks_in_blast")
        escape_time = ctrl.Antecedent(np.arange(0.0, horizon + 0.001, 0.01), "escape_time")
        rock_size = ctrl.Antecedent(np.arange(1.0, 4.001, 0.01), "rock_size")
        drop = ctrl.Consequent(np.arange(-1.0, 1.001, 0.02), "drop")
        need = genes["mine_hits_need"]
        rocks_in_blast["few"] = fuzz.zmf(rocks_in_blast.universe, need - 1.5, need)
        rocks_in_blast["some"] = fuzz.trimf(rocks_in_blast.universe, [need - 1.5, need, need + 2.0])
        rocks_in_blast["many"] = fuzz.smf(rocks_in_blast.universe, need, need + 2.0)
        escape_safe = genes["mine_escape_safe"]
        escape_time["risky"] = fuzz.zmf(escape_time.universe, escape_safe - 0.6, escape_safe)
        escape_time["safe"] = fuzz.smf(escape_time.universe, escape_safe - 0.6, escape_safe)
        rock_size["small"] = fuzz.zmf(rock_size.universe, 1.5, 3.0)
        rock_size["big"] = fuzz.smf(rock_size.universe, 1.5, 3.0)
        drop["no"] = fuzz.trimf(drop.universe, [-1, -1, 0])
        drop["yes"] = fuzz.trimf(drop.universe, [0, 1, 1])
        rules = [
            ctrl.Rule(rocks_in_blast["many"] & escape_time["safe"], drop["yes"]),
            ctrl.Rule(rocks_in_blast["some"] & escape_time["safe"] & rock_size["big"], drop["yes"]),
            ctrl.Rule(rocks_in_blast["some"] & rock_size["small"], drop["no"]),
            ctrl.Rule(rocks_in_blast["few"], drop["no"]),
            ctrl.Rule(escape_time["risky"], drop["no"]),
        ]
        self.mine_sim = ctrl.ControlSystemSimulation(_CachedControlSystem(rules), flush_after_run=1)

    def _aim_turn(self, error_deg: float) -> float:
        """Run the aim FIS. Its rule base is written for 30 Hz (6 deg per frame at
        180 deg/s); rescale the error so it stays a one-frame correction at any rate."""
        scaled_error = error_deg * self.AIM_RULES_DT / self.dt
        self.aim_sim.input["aim_error"] = float(np.clip(scaled_error, -12.0, 12.0))
        self.aim_sim.compute()
        return float(self.aim_sim.output["turn"])

    # ============================================================ sensing
    def _rocks_claimed_by_bullets(self, game_state, rocks, map_w, map_h) -> np.ndarray:
        """Boolean mask: asteroid already on course to be hit by a bullet in flight."""
        n_rocks = rocks.shape[0]
        claimed = np.zeros(n_rocks, dtype=bool)
        bullets = game_state["bullets"]
        if not bullets or n_rocks == 0:
            return claimed
        bullet_arr = np.array([(b["position"][0], b["position"][1], b["velocity"][0], b["velocity"][1])
                               for b in bullets], dtype=float)
        bullet_x, bullet_y = bullet_arr[:, 0:1], bullet_arr[:, 1:2]
        bullet_vx, bullet_vy = bullet_arr[:, 2:3], bullet_arr[:, 3:4]
        # time until each bullet leaves the map (bullets do not wrap)
        with np.errstate(divide="ignore", invalid="ignore"):
            exit_time_x = np.where(bullet_vx > 0, (map_w - bullet_x) / bullet_vx,
                                   np.where(bullet_vx < 0, -bullet_x / bullet_vx, np.inf))
            exit_time_y = np.where(bullet_vy > 0, (map_h - bullet_y) / bullet_vy,
                                   np.where(bullet_vy < 0, -bullet_y / bullet_vy, np.inf))
        exit_time = np.minimum(exit_time_x, exit_time_y)
        # rock relative to bullet: position and velocity (bullets x rocks)
        rel_x = rocks[None, :, COL_X] - bullet_x
        rel_y = rocks[None, :, COL_Y] - bullet_y
        rel_vx = rocks[None, :, COL_VX] - bullet_vx
        rel_vy = rocks[None, :, COL_VY] - bullet_vy
        radius = rocks[None, :, COL_RADIUS]
        # solve |rel + rel_v * t| = radius for the entry time t
        quad_a = rel_vx * rel_vx + rel_vy * rel_vy
        quad_b = 2.0 * (rel_x * rel_vx + rel_y * rel_vy)
        quad_c = rel_x * rel_x + rel_y * rel_y - radius * radius
        discriminant = quad_b * quad_b - 4.0 * quad_a * quad_c
        touches = discriminant >= 0
        entry_time = np.where(touches, (-quad_b - np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * quad_a), np.inf)
        entry_time = np.where(quad_c <= 0, 0.0, entry_time)
        hits = touches & (entry_time >= 0) & (entry_time <= exit_time)
        entry_time = np.where(hits, entry_time, np.inf)
        first_rock = np.argmin(entry_time, axis=1)
        bullet_hits_something = np.isfinite(entry_time[np.arange(len(bullets)), first_rock])
        claimed[first_rock[bullet_hits_something]] = True
        return claimed

    def _firing_solutions(self, ship_x, ship_y, ship_vx, ship_vy, heading, rocks, map_w, map_h,
                          min_fire_frame):
        """Intercept solutions for every asteroid and each of its 9 wrap images.

        Returns per-asteroid best (time_to_hit, aim_angle, bullet_flight_time,
        valid, fire_frame, intercept_x, intercept_y). The bullet leaves at the
        end of frame `fire_frame` (1 = this frame), from the ship's position
        then, 20 m ahead of the ship, at 800 m/s.
        """
        dt = self.dt
        bullet_speed = self.BULLET_SPEED
        spawn_ahead = self.BULLET_SPAWN_AHEAD
        n_rocks = rocks.shape[0]
        # the 9 copies of the map a rock can be "seen" in (bullets don't wrap, rocks do)
        wrap_dx, wrap_dy = np.meshgrid(np.array([-map_w, 0.0, map_w]), np.array([-map_h, 0.0, map_h]))
        wrap_dx, wrap_dy = wrap_dx.ravel(), wrap_dy.ravel()
        rock_x = rocks[:, COL_X:COL_X + 1] + wrap_dx[None, :]
        rock_y = rocks[:, COL_Y:COL_Y + 1] + wrap_dy[None, :]
        rock_vx = rocks[:, COL_VX:COL_VX + 1]
        rock_vy = rocks[:, COL_VY:COL_VY + 1]

        def solve(fire_frame):
            fire_time = fire_frame * dt
            ship_x_then = ship_x + ship_vx * fire_time
            ship_y_then = ship_y + ship_vy * fire_time
            rel_x = rock_x + rock_vx * fire_time - ship_x_then
            rel_y = rock_y + rock_vy * fire_time - ship_y_then
            # |rel + rock_v * t| = spawn_ahead + bullet_speed * t
            quad_a = rock_vx * rock_vx + rock_vy * rock_vy - bullet_speed * bullet_speed
            quad_b = 2.0 * (rel_x * rock_vx + rel_y * rock_vy) - 2.0 * spawn_ahead * bullet_speed
            quad_c = rel_x * rel_x + rel_y * rel_y - spawn_ahead * spawn_ahead
            discriminant = np.maximum(quad_b * quad_b - 4.0 * quad_a * quad_c, 0.0)
            flight_time = (-quad_b - np.sqrt(discriminant)) / (2.0 * quad_a)
            flight_time = np.maximum(flight_time, 0.0)
            intercept_x = rock_x + rock_vx * (fire_time + flight_time)
            intercept_y = rock_y + rock_vy * (fire_time + flight_time)
            aim_angle = np.arctan2(intercept_y - ship_y_then, intercept_x - ship_x_then)
            return aim_angle, flight_time, intercept_x, intercept_y

        # fire frame = max(frames needed to turn, frames until the gun is ready); iterate to converge
        fire_frame = np.full((n_rocks, 9), float(min_fire_frame))
        for _ in range(3):
            aim_angle, flight_time, intercept_x, intercept_y = solve(fire_frame)
            turn_needed = np.abs((aim_angle - heading + math.pi) % (2 * math.pi) - math.pi)
            frames_to_turn = np.ceil(np.degrees(turn_needed) / (self.MAX_TURN_RATE * dt) - 1e-9)
            fire_frame = np.maximum(np.maximum(frames_to_turn, 1.0), float(min_fire_frame))
        aim_angle, flight_time, intercept_x, intercept_y = solve(fire_frame)
        inside_map = (intercept_x >= 0) & (intercept_x <= map_w) & (intercept_y >= 0) & (intercept_y <= map_h)
        time_to_hit = np.where(inside_map, fire_frame * dt + flight_time, np.inf)
        best_copy = np.argmin(time_to_hit, axis=1)
        rows = np.arange(n_rocks)
        return (time_to_hit[rows, best_copy], aim_angle[rows, best_copy], flight_time[rows, best_copy],
                np.isfinite(time_to_hit[rows, best_copy]), fire_frame[rows, best_copy],
                intercept_x[rows, best_copy], intercept_y[rows, best_copy])

    def _aim_quality(self, ship_x, ship_y, ship_vx, ship_vy, heading_next, rocks, map_w, map_h,
                     claimed) -> float:
        """min |miss| / tolerance for a bullet leaving at the end of this frame with heading_next."""
        dt = self.dt
        bullet_speed = self.BULLET_SPEED
        spawn_ahead = self.BULLET_SPAWN_AHEAD
        unclaimed = ~claimed
        if not np.any(unclaimed):
            return 4.0
        targets = rocks[unclaimed]
        wrap_dx, wrap_dy = np.meshgrid(np.array([-map_w, 0.0, map_w]), np.array([-map_h, 0.0, map_h]))
        rock_x = targets[:, COL_X:COL_X + 1] + wrap_dx.ravel()[None, :] + targets[:, COL_VX:COL_VX + 1] * dt
        rock_y = targets[:, COL_Y:COL_Y + 1] + wrap_dy.ravel()[None, :] + targets[:, COL_VY:COL_VY + 1] * dt
        rock_vx = targets[:, COL_VX:COL_VX + 1]
        rock_vy = targets[:, COL_VY:COL_VY + 1]
        radius = targets[:, COL_RADIUS:COL_RADIUS + 1]
        ship_x_next, ship_y_next = ship_x + ship_vx * dt, ship_y + ship_vy * dt
        rel_x, rel_y = rock_x - ship_x_next, rock_y - ship_y_next
        quad_a = rock_vx * rock_vx + rock_vy * rock_vy - bullet_speed * bullet_speed
        quad_b = 2.0 * (rel_x * rock_vx + rel_y * rock_vy) - 2.0 * spawn_ahead * bullet_speed
        quad_c = rel_x * rel_x + rel_y * rel_y - spawn_ahead * spawn_ahead
        flight_time = np.maximum((-quad_b - np.sqrt(np.maximum(quad_b * quad_b - 4 * quad_a * quad_c, 0.0)))
                                 / (2 * quad_a), 0.0)
        intercept_x, intercept_y = rock_x + rock_vx * flight_time, rock_y + rock_vy * flight_time
        inside_map = (intercept_x >= 0) & (intercept_x <= map_w) & (intercept_y >= 0) & (intercept_y <= map_h)
        bullet_travel = spawn_ahead + bullet_speed * flight_time
        aim_angle = np.arctan2(intercept_y - ship_y_next, intercept_x - ship_x_next)
        miss_angle = np.abs((aim_angle - heading_next + math.pi) % (2 * math.pi) - math.pi)
        tolerance = np.arctan2(np.maximum(radius - 1.0, 1.0), np.maximum(bullet_travel, 1.0))
        quality = np.where(inside_map, miss_angle / tolerance, np.inf)
        return float(min(4.0, np.min(quality)))

    def _time_to_impact(self, ship_x, ship_y, speed, heading, obstacles, mines, map_w, map_h,
                        manoeuvres: List[Manoeuvre], ignore_before=0.0):
        """Simulate each manoeuvre; return predicted time to first impact (s) for each.

        manoeuvres: list of (thrust, heading_change) — turn by heading_change
                    radians at the max turn rate, then hold that heading,
                    while applying `thrust`.
        obstacles:  (m,5) rows [x, y, vx, vy, radius] (asteroids + other ships)
        mines:      list of (x, y, time_left)
        ignore_before: impacts before this time do not count (respawn shield)
        """
        genes = self.genes
        horizon = genes["horizon"]
        step = 2.0 * self.dt
        n_steps = int(round(horizon / step))
        n_man = len(manoeuvres)
        thrust = np.array([m[0] for m in manoeuvres], dtype=float)
        heading_change = np.array([m[1] for m in manoeuvres], dtype=float)
        max_turn = math.radians(self.MAX_TURN_RATE)
        velocity = np.full(n_man, float(speed))
        offset_x = np.zeros(n_man)
        offset_y = np.zeros(n_man)
        path_x = np.empty((n_steps, n_man))  # ship displacement from now, per step and manoeuvre
        path_y = np.empty((n_steps, n_man))
        times = (np.arange(n_steps) + 1) * step
        for i in range(n_steps):
            t_mid = times[i] - 0.5 * step
            ship_heading = heading + np.sign(heading_change) * np.minimum(max_turn * t_mid, np.abs(heading_change))
            moving_dir = np.sign(velocity)
            moving_dir = np.where(moving_dir == 0, np.sign(thrust), moving_dir)
            accel = thrust - self.DRAG * moving_dir
            new_velocity = velocity + accel * step
            # drag alone cannot reverse the motion
            stopped = (np.abs(thrust) < self.DRAG) & (np.sign(new_velocity) != np.sign(velocity)) & (velocity != 0)
            new_velocity = np.where(stopped, 0.0, new_velocity)
            new_velocity = np.clip(new_velocity, -self.MAX_SPEED, self.MAX_SPEED)
            mean_velocity = 0.5 * (velocity + new_velocity)
            offset_x = offset_x + mean_velocity * np.cos(ship_heading) * step
            offset_y = offset_y + mean_velocity * np.sin(ship_heading) * step
            velocity = new_velocity
            path_x[i] = offset_x
            path_y[i] = offset_y
        impact_time = np.full(n_man, horizon)
        if obstacles.shape[0]:
            # prefilter: keep only obstacles that can reach the disk the ship can reach
            obs_x = wrap_offset(obstacles[:, 0] - ship_x, map_w)
            obs_y = wrap_offset(obstacles[:, 1] - ship_y, map_h)
            ship_reach = np.minimum(abs(speed) * times + 0.5 * (self.MAX_THRUST - self.DRAG) * times ** 2,
                                    self.MAX_SPEED * times)
            future_x = wrap_offset(obs_x[None, :] + obstacles[None, :, 2] * times[:, None], map_w)
            future_y = wrap_offset(obs_y[None, :] + obstacles[None, :, 3] * times[:, None], map_h)
            hit_radius = obstacles[:, 4] + self.SHIP_RADIUS + genes["buffer"]
            reachable = (np.hypot(future_x, future_y) < (ship_reach[:, None] + hit_radius[None, :])).any(axis=0)
            obstacles = obstacles[reachable]
        if obstacles.shape[0]:
            obs_x = wrap_offset(obstacles[:, 0] - ship_x, map_w)
            obs_y = wrap_offset(obstacles[:, 1] - ship_y, map_h)
            hit_radius = obstacles[:, 4] + self.SHIP_RADIUS + genes["buffer"]
            # obstacle relative to the simulated ship: (steps, manoeuvres, obstacles), wrapped
            rel_x = obs_x[None, None, :] + obstacles[None, None, :, 2] * times[:, None, None] - path_x[:, :, None]
            rel_y = obs_y[None, None, :] + obstacles[None, None, :, 3] * times[:, None, None] - path_y[:, :, None]
            rel_x = wrap_offset(rel_x, map_w)
            rel_y = wrap_offset(rel_y, map_h)
            collides = (rel_x * rel_x + rel_y * rel_y) < (hit_radius * hit_radius)[None, None, :]
            any_collision = collides.any(axis=2) & (times >= ignore_before)[:, None]  # (steps, manoeuvres)
            first_step = np.where(any_collision.any(axis=0), np.argmax(any_collision, axis=0), -1)
            impact_time = np.where(first_step >= 0, times[np.maximum(first_step, 0)] - step, horizon)
            if ignore_before <= 0.0:
                # already touching now counts as immediate
                gap_now = np.hypot(obs_x, obs_y) - (obstacles[:, 4] + self.SHIP_RADIUS)
                if np.any(gap_now < 0):
                    impact_time = np.zeros(n_man)
        for (mine_x, mine_y, time_left) in mines:
            step_idx = int(min(n_steps - 1, max(0, round(time_left / step) - 1)))
            mine_dx = wrap_offset(mine_x - ship_x, map_w) - path_x[step_idx]
            mine_dy = wrap_offset(mine_y - ship_y, map_h) - path_y[step_idx]
            safe_distance = self.MINE_BLAST_RADIUS + self.SHIP_RADIUS + genes["buffer"]
            if time_left > horizon:  # detonation beyond the horizon: must be on the way out
                safe_distance -= self.MAX_SPEED * (time_left - horizon)
            inside_blast = np.hypot(mine_dx, mine_dy) < safe_distance
            if time_left >= ignore_before:
                # ending inside the blast: report the last moment we could still
                # start running (not the detonation time), so we leave early
                latest_start = max(0.0, min(time_left, horizon) - genes["mine_flee_time"])
                impact_time = np.where(inside_blast, np.minimum(impact_time, latest_start), impact_time)
        return np.clip(impact_time, 0.0, horizon)

    # ============================================================== main
    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        self.eval_frames += 1
        genes = self.genes
        self.dt = dt = float(game_state["delta_time"]) or self.AIM_RULES_DT
        asteroids = game_state["asteroids"]
        if not asteroids:
            return 0.0, 0.0, False, False
        map_w, map_h = game_state["map_size"]
        ship_x, ship_y = ship_state["position"]
        ship_vx, ship_vy = ship_state["velocity"]
        speed = float(ship_state["speed"])
        heading = math.radians(float(ship_state["heading"]))
        my_id = ship_state["id"]

        rocks = np.array([(a["position"][0], a["position"][1], a["velocity"][0], a["velocity"][1],
                           a["radius"], a["size"]) for a in asteroids], dtype=float)
        n_rocks = rocks.shape[0]

        # ---------- obstacles: asteroids + other live ships
        obstacle_rows = [rocks[:, :5]]
        for other in game_state["ships"]:
            if other["id"] != my_id:
                obstacle_rows.append(np.array([[other["position"][0], other["position"][1],
                                                other["velocity"][0], other["velocity"][1],
                                                other["radius"]]], dtype=float))
        obstacles = np.vstack(obstacle_rows)
        mines = [(m["position"][0], m["position"][1], m["remaining_time"]) for m in game_state["mines"]]

        # ---------- threat sensing (relative to a ship that holds its velocity)
        rel_x = wrap_offset(rocks[:, COL_X] - ship_x, map_w)
        rel_y = wrap_offset(rocks[:, COL_Y] - ship_y, map_h)
        rel_vx = rocks[:, COL_VX] - ship_vx
        rel_vy = rocks[:, COL_VY] - ship_vy
        hit_radius = rocks[:, COL_RADIUS] + self.SHIP_RADIUS + genes["buffer"]
        quad_a = rel_vx * rel_vx + rel_vy * rel_vy + 1e-9
        quad_b = 2 * (rel_x * rel_vx + rel_y * rel_vy)
        quad_c = rel_x * rel_x + rel_y * rel_y - hit_radius * hit_radius
        discriminant = quad_b * quad_b - 4 * quad_a * quad_c
        rock_time_to_collision = np.where(discriminant >= 0,
                                          (-quad_b - np.sqrt(np.maximum(discriminant, 0))) / (2 * quad_a), np.inf)
        rock_time_to_collision = np.where(quad_c <= 0, 0.0, rock_time_to_collision)
        rock_time_to_collision = np.where(rock_time_to_collision < 0, np.inf, rock_time_to_collision)
        bearing_off_nose = np.abs(wrap_angle(np.arctan2(rel_y, rel_x) - heading)) if n_rocks else np.zeros(0)
        in_front = bearing_off_nose < math.radians(60)

        # ---------- targeting
        claimed = self._rocks_claimed_by_bullets(game_state, rocks, map_w, map_h)
        cooldown = 0.0 if ship_state["can_fire"] else float(ship_state["fire_cooldown"])
        min_fire_frame = int(round(cooldown / dt)) + 1 if cooldown > 1e-9 else 1
        (time_to_hit, aim_angle, flight_time, has_solution, fire_frame,
         intercept_x, intercept_y) = self._firing_solutions(
            ship_x, ship_y, ship_vx, ship_vy, heading, rocks, map_w, map_h, min_fire_frame)
        threat = np.clip(1.0 - rock_time_to_collision / genes["threat_T"], 0.0, 1.0)
        target_cost = (fire_frame * dt + genes["w_tau"] * flight_time
                       - genes["w_threat"] * threat
                       - genes["front_bonus"] * threat * in_front)
        if self.previous_target_position is not None:
            prev_x, prev_y = self.previous_target_position
            dist_to_previous = np.hypot(rocks[:, COL_X] - prev_x, rocks[:, COL_Y] - prev_y)
            target_cost = target_cost - genes["keep_bonus"] * (dist_to_previous < 6.0)
        target_cost = np.where(has_solution & ~claimed, target_cost, np.inf)
        target = int(np.argmin(target_cost))
        has_target = bool(np.isfinite(target_cost[target]))
        if has_target:
            self.previous_target_position = (rocks[target, COL_X] + rocks[target, COL_VX] * dt,
                                             rocks[target, COL_Y] + rocks[target, COL_VY] * dt)
            aim_error_deg = math.degrees(wrap_angle(aim_angle[target] - heading))
            target_distance = float(math.hypot(intercept_x[target] - ship_x, intercept_y[target] - ship_y))
        else:
            self.previous_target_position = None
            # nothing shootable: face the nearest rock so we are ready
            nearest = int(np.argmin(np.hypot(rel_x, rel_y)))
            aim_error_deg = math.degrees(wrap_angle(math.atan2(rel_y[nearest], rel_x[nearest]) - heading))
            target_distance = float(math.hypot(rel_x[nearest], rel_y[nearest]))

        aim_turn_rate = self._aim_turn(aim_error_deg)

        # ---------- look-ahead: stay / forward / reverse while aiming, plus
        # "turn to a new heading and go" escapes
        respawn_left = float(ship_state["respawn_time_left"])
        aim_heading_change = math.radians(aim_error_deg)
        STAY, FORWARD, REVERSE, FIRST_ESCAPE = 0, 1, 2, 3
        manoeuvres: List[Manoeuvre] = [(0.0, aim_heading_change),
                                       (self.MAX_THRUST, aim_heading_change),
                                       (-self.MAX_THRUST, aim_heading_change)]
        manoeuvres += [(self.MAX_THRUST, math.radians(d)) for d in ESCAPE_TURNS_FORWARD]
        manoeuvres += [(-self.MAX_THRUST, math.radians(d)) for d in ESCAPE_TURNS_REVERSE]
        impact_times = self._time_to_impact(ship_x, ship_y, speed, heading, obstacles, mines, map_w, map_h,
                                            manoeuvres, ignore_before=respawn_left)
        t_stay = float(impact_times[STAY])
        t_forward = float(impact_times[FORWARD])
        t_reverse = float(impact_times[REVERSE])

        self.thrust_sim.input["t_stay"] = t_stay
        self.thrust_sim.input["t_forward"] = t_forward
        self.thrust_sim.input["t_reverse"] = t_reverse
        self.thrust_sim.input["target_distance"] = float(np.clip(target_distance, 0, 1200))
        self.thrust_sim.input["forward_advantage"] = t_forward - t_reverse
        self.thrust_sim.compute()
        thrust = float(self.thrust_sim.output["thrust"])
        turn_rate = aim_turn_rate

        best_straight_time = max(t_stay, t_forward, t_reverse)
        # escape candidates: small bonus for sticking with the previous escape heading
        escape_scores = impact_times[FIRST_ESCAPE:].copy()
        if self.previous_escape_heading is not None:
            escape_headings = np.array([heading + m[1] for m in manoeuvres[FIRST_ESCAPE:]])
            same_as_before = np.abs(wrap_angle(escape_headings - self.previous_escape_heading)) < math.radians(30)
            escape_scores = escape_scores + 0.15 * same_as_before
        best_escape = FIRST_ESCAPE + int(np.argmax(escape_scores))
        escaping = False
        if best_straight_time < genes["t_safe"]:
            self.escape_sim.input["best_straight_time"] = best_straight_time
            self.escape_sim.input["turn_gain"] = float(impact_times[best_escape] - best_straight_time)
            self.escape_sim.compute()
            if self.escape_sim.output["escape"] > 0.5:
                escaping = True
                thrust = manoeuvres[best_escape][0]
                self.previous_escape_heading = heading + manoeuvres[best_escape][1]
                turn_rate = self._aim_turn(math.degrees(manoeuvres[best_escape][1]))
        if not escaping:
            self.previous_escape_heading = None

        # ---------- fire
        heading_next = heading + math.radians(turn_rate) * dt
        aim_quality = self._aim_quality(ship_x, ship_y, ship_vx, ship_vy, heading_next, rocks, map_w, map_h,
                                        claimed)
        self.fire_sim.input["aim_quality"] = aim_quality
        self.fire_sim.input["time_to_impact"] = float(min(t_stay, 3.0))
        self.fire_sim.compute()
        fire = bool(self.fire_sim.output["fire"] > 0.0)

        # respawn invulnerability ends when we shoot: only shoot once the chosen
        # manoeuvre is predicted to stay clear without the shield
        if respawn_left > 0.0:
            if escaping:
                chosen = best_escape
            elif thrust > 200.0:
                chosen = FORWARD
            elif thrust < -200.0:
                chosen = REVERSE
            else:
                chosen = STAY
            t_chosen_unshielded = float(self._time_to_impact(ship_x, ship_y, speed, heading, obstacles, mines,
                                                             map_w, map_h, [manoeuvres[chosen]])[0])
            if t_chosen_unshielded < genes["respawn_safe"]:
                fire = False

        # ---------- mines
        drop_mine = False
        if (self.use_mines and ship_state["can_deploy_mine"] and int(ship_state["mines_remaining"]) != 0
                and float(ship_state["respawn_time_left"]) <= 0.0 and not mines):
            drop_mine = self._should_drop_mine(ship_x, ship_y, speed, heading, rocks, obstacles, map_w, map_h,
                                               aim_heading_change)

        thrust = float(np.clip(thrust, -self.MAX_THRUST, self.MAX_THRUST))
        turn_rate = float(np.clip(turn_rate, -self.MAX_TURN_RATE, self.MAX_TURN_RATE))
        return thrust, turn_rate, fire, drop_mine

    def _should_drop_mine(self, ship_x, ship_y, speed, heading, rocks, obstacles, map_w, map_h,
                          aim_heading_change) -> bool:
        genes = self.genes
        fuse = self.MINE_FUSE_TIME
        # rocks predicted inside the blast when the fuse ends
        future_dx = wrap_offset(rocks[:, COL_X] + rocks[:, COL_VX] * fuse - ship_x, map_w)
        future_dy = wrap_offset(rocks[:, COL_Y] + rocks[:, COL_VY] * fuse - ship_y, map_h)
        in_blast = np.hypot(future_dx, future_dy) < (self.MINE_BLAST_RADIUS + rocks[:, COL_RADIUS])
        n_in_blast = int(np.sum(in_blast))
        if n_in_blast < max(1, genes["mine_hits_need"] - 1.5):
            return False
        # escape safety with the hypothetical mine under us
        escapes: List[Manoeuvre] = [(self.MAX_THRUST, aim_heading_change), (-self.MAX_THRUST, aim_heading_change)]
        escapes += [(self.MAX_THRUST, math.radians(d)) for d in ESCAPE_TURNS_FORWARD]
        escape_times = self._time_to_impact(ship_x, ship_y, speed, heading, obstacles,
                                            [(ship_x, ship_y, fuse)], map_w, map_h, escapes)
        self.mine_sim.input["rocks_in_blast"] = float(min(n_in_blast, 15))
        self.mine_sim.input["escape_time"] = float(np.max(escape_times))
        self.mine_sim.input["rock_size"] = float(np.mean(rocks[in_blast, COL_SIZE]))
        self.mine_sim.compute()
        return bool(self.mine_sim.output["drop"] > 0.0)

    @property
    def name(self) -> str:
        return "Group9 Fuzzy" if self.use_mines else "Group9 Fuzzy (no mines)"


class Group9FuzzyControllerNoMines(Group9FuzzyController):
    def __init__(self, genes: Optional[Dict[str, float]] = None) -> None:
        super().__init__(genes=genes, use_mines=False)
