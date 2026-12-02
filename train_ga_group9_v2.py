# GA trainer for team_controller_group9_v2.py (mine-focused + light survival genes).
# fitness = hits - 180*deaths + 8*mines_used  (reward useful mines without suicides)
#
# MPLCONFIGDIR=/tmp/mpl .venv/bin/python train_ga_group9_v2.py --apply

import argparse
import json
import random
import re
import time
from multiprocessing import Pool

from kesslergame import Scenario, TrainerEnvironment, GraphicsType

from team_controller_group9_v2 import TeamController, GA_GENES

# Freeze the proven dodge/aim stack; evolve mine behavior + small flee tweaks
BOUNDS = {
    "mine_near": (90.0, 145.0),
    "mine_count_need": (2.0, 5.0),
    "mine_threshold": (-0.15, 0.35),
    "mine_clear": (25.0, 55.0),
    "mine_sector_half": (0.45, 1.1),
    "mine_max_size2": (0.0, 1.0),   # 0 = size-1 only packs
    "mine_max_big": (0.0, 1.0),     # usually 0 — bigs in blast multiply debris
    "flee_time": (0.7, 1.5),
}


def run_game(args):
    genes, seed, time_limit = args
    full = dict(GA_GENES)
    full.update(genes)
    ctrl = TeamController(full)
    sc = Scenario(
        name="ga_v2",
        num_asteroids=10,
        seed=seed,
        ship_states=[
            {"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3}
        ],
        map_size=(1000, 800),
        time_limit=time_limit,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False,
    )
    game = TrainerEnvironment(
        settings={
            "perf_tracker": False,
            "graphics_type": GraphicsType.NoGraphics,
            "frequency": 30,
        }
    )
    score, _ = game.run(scenario=sc, controllers=[ctrl])
    t = score.teams[0]
    mines_used = 3 - int(t.mines_remaining)
    return t.asteroids_hit, t.deaths, mines_used


def evaluate(pool, population, seeds, time_limit):
    jobs = [(g, s, time_limit) for g in population for s in seeds]
    res = pool.map(run_game, jobs, chunksize=1)
    out = []
    n = len(seeds)
    for i in range(len(population)):
        chunk = res[i * n : (i + 1) * n]
        hits = sum(c[0] for c in chunk)
        deaths = sum(c[1] for c in chunk)
        mines = sum(c[2] for c in chunk)
        # Prefer hits; punish deaths hard; small bonus for actually using mines safely
        fit = hits - 180.0 * deaths + 6.0 * mines
        out.append((fit, hits, deaths, mines))
    return out


def clamp(g):
    return {k: min(max(float(v), BOUNDS[k][0]), BOUNDS[k][1]) for k, v in g.items()}


def random_individual(rng, base=None):
    if base is not None:
        out = {}
        for k, (lo, hi) in BOUNDS.items():
            b = base.get(k, (lo + hi) / 2)
            out[k] = b * rng.uniform(0.8, 1.2) if b != 0 else rng.uniform(lo, hi)
        return clamp(out)
    return {k: rng.uniform(*BOUNDS[k]) for k in BOUNDS}


def crossover(rng, a, b):
    return {k: rng.random() * a[k] + (1 - rng.random()) * b[k] for k in BOUNDS}


def mutate(rng, g, rate=0.4, scale=0.15):
    out = dict(g)
    for k, (lo, hi) in BOUNDS.items():
        if rng.random() < rate:
            out[k] += rng.gauss(0.0, scale * (hi - lo))
    return clamp(out)


def tournament(rng, pop, fit, k=3):
    idx = rng.sample(range(len(pop)), k)
    return pop[max(idx, key=lambda i: fit[i][0])]


def apply_genes(path: str, best: dict) -> None:
    text = open(path).read()
    # Replace only the mine_* / flee_time entries inside GA_GENES
    for k, v in best.items():
        pat = rf'("{k}":\s*)[-+eE0-9.]+'
        repl = rf"\g<1>{v:.4f}"
        text2, n = re.subn(pat, repl, text, count=1)
        if n == 0:
            raise SystemExit(f"could not patch gene {k}")
        text = text2
    open(path, "w").write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--time", type=float, default=50.0)
    ap.add_argument("--rng", type=int, default=11)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.rng)
    train_seeds = [rng.randrange(10_000, 99_999) for _ in range(args.seeds)]
    print("train seeds", train_seeds, flush=True)

    base = {k: float(GA_GENES.get(k, sum(BOUNDS[k]) / 2)) for k in BOUNDS}
    pop = [dict(base)] + [random_individual(rng, base) for _ in range(args.pop // 2 - 1)]
    pop += [random_individual(rng) for _ in range(args.pop - len(pop))]
    pop = [clamp(g) for g in pop]

    t0 = time.time()
    best_g, best_f = dict(base), -1e18
    with Pool() as pool:
        for gen in range(args.gens):
            fit = evaluate(pool, pop, train_seeds, args.time)
            ranked = sorted(range(len(pop)), key=lambda i: fit[i][0], reverse=True)
            if fit[ranked[0]][0] > best_f:
                best_f = fit[ranked[0]][0]
                best_g = dict(pop[ranked[0]])
            f0 = fit[ranked[0]]
            print(
                f"gen {gen+1}/{args.gens} best_fit={f0[0]:.1f} hits={f0[1]} "
                f"deaths={f0[2]} mines={f0[3]} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
            elites = [dict(pop[i]) for i in ranked[:2]]
            children = []
            while len(elites) + len(children) < args.pop:
                p1 = tournament(rng, pop, fit)
                p2 = tournament(rng, pop, fit)
                child = mutate(rng, clamp(crossover(rng, p1, p2)))
                children.append(child)
            pop = elites + children

    print("BEST", best_g, flush=True)
    print("BEST_FIT", best_f, flush=True)
    open("best_genes_group9_v2.json", "w").write(json.dumps(best_g, indent=2))

    # holdout check
    with Pool() as pool:
        hold = [rng.randrange(100_000, 999_999) for _ in range(8)]
        hf = evaluate(pool, [best_g], hold, args.time)[0]
        print(f"holdout fit={hf[0]:.1f} hits={hf[1]} deaths={hf[2]} mines={hf[3]}", flush=True)

    if args.apply:
        apply_genes("team_controller_group9_v2.py", best_g)
        print("applied to team_controller_group9_v2.py", flush=True)


if __name__ == "__main__":
    main()
