# Genetic-algorithm trainer for the Group 9 Kessler fuzzy controller.
# fitness = sum(asteroids_hit over training seeds) - 200 * sum(deaths)
#
# Usage:  MPLCONFIGDIR=/tmp/mpl .venv/bin/python train_ga_group9.py [--pop 24] [--gens 16] [--apply]

import argparse
import json
import random
import re
import time
from multiprocessing import Pool

from kesslergame import Scenario, TrainerEnvironment, GraphicsType

from team_controller_group9 import TeamController, GA_GENES

# gene -> (low, high)
BOUNDS = {
    "thrust_near": (40.0, 160.0),
    "thrust_far": (180.0, 450.0),
    "thrust_gain": (0.0, 1.5),
    "push_gain": (0.6, 1.0),
    "dodge_margin": (35.0, 110.0),
    "dodge_tca": (0.9, 2.4),
    "safe_margin": (70.0, 190.0),
    "aim_gain": (0.7, 1.3),
    "fire_cone": (0.12, 0.6),
    "dodge_fire_cone": (0.15, 0.7),
    "shield_safe": (0.8, 3.0),
    "esc_lam": (6.0, 40.0),
    "esc_speed": (120.0, 240.0),
    "target_range": (180.0, 450.0),
    "mine_near": (60.0, 100.0),
    "mine_count_need": (2.0, 4.0),
    "mine_threshold": (-0.1, 0.4),
    "mine_clear": (40.0, 90.0),
    "flee_time": (0.7, 1.2),
}


def run_game(args):
    genes, seed, time_limit = args
    ctrl = TeamController(genes)
    sc = Scenario(
        name="ga", num_asteroids=10, seed=seed,
        ship_states=[{"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3}],
        map_size=(1000, 800), time_limit=time_limit, ammo_limit_multiplier=0, stop_if_no_ammo=False,
    )
    game = TrainerEnvironment(settings={"perf_tracker": False, "graphics_type": GraphicsType.NoGraphics, "frequency": 30})
    score, _ = game.run(scenario=sc, controllers=[ctrl])
    t = score.teams[0]
    return t.asteroids_hit, t.deaths


def evaluate(pool, population, seeds, time_limit):
    jobs = [(g, s, time_limit) for g in population for s in seeds]
    res = pool.map(run_game, jobs, chunksize=1)
    out = []
    n = len(seeds)
    for i in range(len(population)):
        chunk = res[i * n:(i + 1) * n]
        hits = sum(c[0] for c in chunk)
        deaths = sum(c[1] for c in chunk)
        out.append((hits - 200 * deaths, hits, deaths))
    return out


def clamp(g):
    return {k: min(max(v, BOUNDS[k][0]), BOUNDS[k][1]) for k, v in g.items()}


def random_individual(rng, base=None):
    if base is not None:
        return clamp({k: base[k] * rng.uniform(0.85, 1.15) if base[k] != 0 else rng.uniform(*BOUNDS[k]) for k in BOUNDS})
    return {k: rng.uniform(*BOUNDS[k]) for k in BOUNDS}


def crossover(rng, a, b):
    child = {}
    for k in BOUNDS:
        w = rng.random()
        child[k] = w * a[k] + (1 - w) * b[k]
    return child


def mutate(rng, g, rate=0.3, scale=0.12):
    out = dict(g)
    for k, (lo, hi) in BOUNDS.items():
        if rng.random() < rate:
            out[k] += rng.gauss(0.0, scale * (hi - lo))
    return clamp(out)


def tournament(rng, pop, fit, k=3):
    idx = rng.sample(range(len(pop)), k)
    return pop[max(idx, key=lambda i: fit[i][0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--gens", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--rng", type=int, default=7)
    ap.add_argument("--apply", action="store_true", help="write best genes into team_controller_group9.py")
    args = ap.parse_args()
    assert args.pop >= 16 and args.gens >= 12

    rng = random.Random(args.rng)
    train_seeds = [rng.randrange(10_000, 99_999) for _ in range(args.seeds)]
    val_seeds = [rng.randrange(100_000, 999_999) for _ in range(24)]
    print("train seeds", train_seeds, flush=True)

    base = {k: GA_GENES[k] for k in BOUNDS}
    pop = [dict(base)] + [random_individual(rng, base) for _ in range(args.pop // 2 - 1)]
    pop += [random_individual(rng) for _ in range(args.pop - len(pop))]

    best_hist = []
    t0 = time.time()
    with Pool(10) as pool:
        for gen in range(args.gens):
            fit = evaluate(pool, pop, train_seeds, args.time)
            order = sorted(range(len(pop)), key=lambda i: fit[i][0], reverse=True)
            b = order[0]
            print(
                f"gen {gen:02d} best fit {fit[b][0]:.0f} hits {fit[b][1]} deaths {fit[b][2]} "
                f"mean fit {sum(f[0] for f in fit)/len(fit):.0f}  [{time.time()-t0:.0f}s]",
                flush=True,
            )
            best_hist.append((fit[b], dict(pop[b])))
            elite = [pop[i] for i in order[:2]]
            nxt = [dict(e) for e in elite]
            while len(nxt) < args.pop:
                if rng.random() < 0.85:
                    child = crossover(rng, tournament(rng, pop, fit), tournament(rng, pop, fit))
                else:
                    child = dict(tournament(rng, pop, fit))
                nxt.append(mutate(rng, clamp(child)))
            pop = nxt

        # final: re-score the best of every generation on held-out seeds and pick the winner
        cands = []
        seen = set()
        for _, g in sorted(best_hist, key=lambda x: x[0][0], reverse=True)[:8]:
            key = tuple(round(v, 4) for v in g.values())
            if key not in seen:
                seen.add(key)
                cands.append(g)
        vfit = evaluate(pool, cands, val_seeds, args.time)
        for g, f in zip(cands, vfit):
            print("validation fit", f)
        bi = max(range(len(cands)), key=lambda i: vfit[i][0])
        best = {k: round(float(v), 4) for k, v in cands[bi].items()}
        print("BEST validation", vfit[bi])

    print("BEST_GENES =", json.dumps(best, indent=4))
    with open("best_genes_group9.json", "w") as f:
        json.dump(best, f, indent=4)

    if args.apply:
        src = open("team_controller_group9.py").read()
        merged = dict(GA_GENES)
        merged.update(best)
        body = "GA_GENES = {\n" + "".join(f'    "{k}": {merged[k]},\n' for k in GA_GENES) + "}\n"
        src = re.sub(r"GA_GENES = \{.*?\n\}\n", body, src, count=1, flags=re.S)
        open("team_controller_group9.py", "w").write(src)
        print("GA_GENES updated in team_controller_group9.py")


if __name__ == "__main__":
    main()
