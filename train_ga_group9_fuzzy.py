# Genetic tuning of the fuzzy controller in group9_fuzzy_controller.py
# (genetic fuzzy system: the GA evolves membership-function breakpoints and
# targeting weights; the rule bases themselves stay fixed).
#
# fitness = asteroids hit - DEATH_PENALTY * deaths, summed over a batch of
# solo games. The scenario batch is re-sampled every generation (from the
# same families eval_h2h.py uses) so the GA cannot overfit a fixed set; the
# elites are re-scored on the new batch each generation.
#
# usage:
#   python train_ga_group9_fuzzy.py --gens 8 --pop 16 --games 10           # no-mines genes
#   python train_ga_group9_fuzzy.py --mines --gens 6                       # tune mine genes too
#   python train_ga_group9_fuzzy.py ... --apply   # write best genes into DEFAULT_GENES

import argparse
import json
import random
import re
import time
from multiprocessing import Pool

from kesslergame import TrainerEnvironment, GraphicsType

import eval_h2h
from group9_fuzzy_controller import DEFAULT_GENES, Group9FuzzyController

DEATH_PENALTY = 60.0

BOUNDS = {
    "horizon": (2.0, 3.5),
    "buffer": (4.0, 20.0),
    "t_short": (0.5, 1.3),
    "t_safe": (1.6, 2.8),
    "hunt_dist": (250.0, 800.0),
    "hunt_thrust": (60.0, 260.0),
    "esc_gain": (0.2, 1.2),
    "w_tau": (0.0, 1.0),
    "w_threat": (0.0, 1.5),
    "threat_T": (1.0, 3.0),
    "front_bonus": (0.0, 0.5),
    "keep_bonus": (0.0, 0.2),
    "q_on": (0.5, 1.0),
    "q_off": (1.1, 2.5),
    "respawn_safe": (0.8, 2.2),
}
MINE_BOUNDS = {
    "mine_hits_need": (2.0, 8.0),
    "mine_escape_safe": (1.8, 3.0),
    "mine_flee_time": (1.0, 2.2),
}


def run_game(args):
    genes, idx, tl, mines = args
    ctrl = Group9FuzzyController(genes=genes, use_mines=mines)
    sc = eval_h2h.make_scenario(idx, tl, 3)
    sc.ship_states = sc.ship_states[:1]
    g = TrainerEnvironment(settings={"perf_tracker": False, "graphics_type": GraphicsType.NoGraphics,
                                     "frequency": 30, "prints_on": False})
    score, _ = g.run(scenario=sc, controllers=[ctrl])
    t = score.teams[0]
    return t.asteroids_hit, t.deaths


def evaluate(pool, population, idxs, tl, mines):
    jobs = [(g, i, tl, mines) for g in population for i in idxs]
    res = pool.map(run_game, jobs, chunksize=1)
    n = len(idxs)
    out = []
    for p in range(len(population)):
        chunk = res[p * n:(p + 1) * n]
        hits = sum(c[0] for c in chunk)
        deaths = sum(c[1] for c in chunk)
        out.append((hits - DEATH_PENALTY * deaths, hits, deaths))
    return out


def clamp(g, bounds):
    out = {k: min(max(float(v), bounds[k][0]), bounds[k][1]) for k, v in g.items()}
    if "t_safe" in out and "t_short" in out:  # keep the memberships ordered
        out["t_safe"] = max(out["t_safe"], out["t_short"] + 0.5)
    if "horizon" in out and "t_safe" in out:
        out["horizon"] = max(out["horizon"], out["t_safe"] + 0.2)
    if "q_off" in out and "q_on" in out:
        out["q_off"] = max(out["q_off"], out["q_on"] + 0.3)
    return out


def mutate(rng, g, bounds, rate=0.35, scale=0.12):
    out = dict(g)
    for k, (lo, hi) in bounds.items():
        if rng.random() < rate:
            out[k] += rng.gauss(0.0, scale * (hi - lo))
    return clamp(out, bounds)


def crossover(rng, a, b, bounds):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in bounds}


def apply_genes(path, best):
    text = open(path).read()
    for k, v in best.items():
        text, n = re.subn(rf'("{k}":\s*)[-+eE0-9.]+', rf"\g<1>{v:.4f}", text, count=1)
        if n == 0:
            raise SystemExit(f"could not patch gene {k}")
    open(path, "w").write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--games", type=int, default=10, help="scenarios per individual per generation")
    ap.add_argument("--tl", type=float, default=30.0)
    ap.add_argument("--mines", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--procs", type=int, default=15)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bounds = dict(BOUNDS)
    if a.mines:
        bounds.update(MINE_BOUNDS)

    base = {k: DEFAULT_GENES[k] for k in bounds}
    pop = [base] + [mutate(rng, base, bounds, rate=0.6, scale=0.2) for _ in range(a.pop - 1)]
    best, best_fit = base, None
    # scenario pool: indices >= 1000 so training never touches the eval_h2h validation range
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            idxs = rng.sample(range(1000, 3000), a.games)
            t0 = time.time()
            fits = evaluate(pool, pop, idxs, a.tl, a.mines)
            order = sorted(range(len(pop)), key=lambda i: fits[i][0], reverse=True)
            b = order[0]
            base_note = f"(baseline indiv0 fit={fits[0][0]:.0f})" if gen == 0 else ""
            print(f"gen {gen}: best fit={fits[b][0]:.0f} hits={fits[b][1]} deaths={fits[b][2]} "
                  f"median fit={sorted(f[0] for f in fits)[len(fits) // 2]:.0f} {base_note} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
            best, best_fit = pop[b], fits[b]
            print("   genes:", json.dumps({k: round(v, 4) for k, v in best.items()}), flush=True)
            elites = [pop[i] for i in order[:3]]
            new = list(elites)
            while len(new) < a.pop:
                i1, i2 = rng.sample(order[: max(4, a.pop // 2)], 2)
                child = crossover(rng, pop[i1], pop[i2], bounds)
                new.append(mutate(rng, child, bounds))
            pop = new
    print("BEST", json.dumps({k: round(v, 4) for k, v in best.items()}), best_fit)
    if a.apply:
        apply_genes("group9_fuzzy_controller.py", best)
        print("applied to group9_fuzzy_controller.py DEFAULT_GENES")


if __name__ == "__main__":
    main()
