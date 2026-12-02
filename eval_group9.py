# Quick evaluation helper (not part of the submission).
import sys
import time
from multiprocessing import Pool

from kesslergame import Scenario, KesslerGame, TrainerEnvironment, GraphicsType


def run_one(args):
    which, seed, tl, genes = args
    from team_controller_group9 import TeamController
    from test_controller import TestController

    ctrl = TeamController(genes) if which == "team" else TestController()
    sc = Scenario(
        name="e", num_asteroids=10, seed=seed,
        ship_states=[{"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3}],
        map_size=(1000, 800), time_limit=tl, ammo_limit_multiplier=0, stop_if_no_ammo=False,
    )
    g = TrainerEnvironment(settings={"perf_tracker": False, "graphics_type": GraphicsType.NoGraphics, "frequency": 30})
    score, _ = g.run(scenario=sc, controllers=[ctrl])
    t = score.teams[0]
    return which, seed, t.asteroids_hit, t.deaths, t.shots_fired, float(score.sim_time)


if __name__ == "__main__":
    seeds = [101, 202, 303, 404, 505]
    tl = 60
    import json
    which = sys.argv[1] if len(sys.argv) > 1 else "team"
    if len(sys.argv) > 2:
        a = sys.argv[2]
        if ":" in a:
            lo, hi = a.split(":")
            seeds = list(range(int(lo), int(hi)))
        else:
            seeds = [int(s) for s in a.split(",")]
    genes = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    quiet = len(seeds) > 6
    t0 = time.time()
    with Pool(10) as p:
        res = p.map(run_one, [(which, s, tl, genes) for s in seeds])
    for r in res:
        if not quiet:
            print(r)
    print(which, "n", len(res), "TOTAL hits", sum(r[2] for r in res), "mean", round(sum(r[2] for r in res)/len(res),1), "deaths", sum(r[3] for r in res), "shots", sum(r[4] for r in res), "time", round(time.time() - t0, 1))
