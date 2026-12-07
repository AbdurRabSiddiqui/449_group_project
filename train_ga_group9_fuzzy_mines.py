# Genetic tuning of the MINE rule base in group9_fuzzy_controller.py.
#
# The aim / fire / thrust / escape genes stay at the values already evolved by
# train_ga_group9_fuzzy.py; only the mine genes are evolved, with mines enabled:
#   mine_hits_need    rocks predicted in the blast for a "many" verdict
#   mine_escape_safe  predicted safety (s) needed after a drop
#   mine_flee_time    head start (s) we give ourselves to clear a blast
#
# fitness = asteroids hit - DEATH_PENALTY * deaths over a batch of solo games,
# batch re-sampled every generation (same scheme as train_ga_group9_fuzzy.py).
#
# usage:
#   python train_ga_group9_fuzzy_mines.py --gens 6 --pop 12 --games 10
#   python train_ga_group9_fuzzy_mines.py ... --apply   # write best mine genes into DEFAULT_GENES

import argparse
import json
import random
import time
from multiprocessing import Pool

from group9_fuzzy_controller import DEFAULT_GENES
from train_ga_group9_fuzzy import MINE_BOUNDS, apply_genes, crossover, evaluate, mutate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=6)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--games", type=int, default=10, help="scenarios per individual per generation")
    ap.add_argument("--tl", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--procs", type=int, default=15)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bounds = MINE_BOUNDS

    base = {k: DEFAULT_GENES[k] for k in bounds}
    pop = [base] + [mutate(rng, base, bounds, rate=0.8, scale=0.25) for _ in range(a.pop - 1)]
    best = base
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            # scenario pool 3000-5000: disjoint from the other GA and from eval_h2h validation
            idxs = rng.sample(range(3000, 5000), a.games)
            t0 = time.time()
            fits = evaluate(pool, pop, idxs, a.tl, True)
            order = sorted(range(len(pop)), key=lambda i: fits[i][0], reverse=True)
            b = order[0]
            print(f"gen {gen}: best fit={fits[b][0]:.0f} hits={fits[b][1]} deaths={fits[b][2]} "
                  f"| baseline-in-pop fit={fits[0][0]:.0f} "
                  f"median={sorted(f[0] for f in fits)[len(fits) // 2]:.0f} [{time.time() - t0:.0f}s]", flush=True)
            best = pop[b]
            print("   genes:", json.dumps({k: round(v, 4) for k, v in best.items()}), flush=True)
            # keep the hand-set baseline in slot 0 every generation as a reference point
            elites = [pop[i] for i in order[:3]]
            new = [base] + [e for e in elites if e is not base][:3]
            while len(new) < a.pop:
                i1, i2 = rng.sample(order[: max(4, a.pop // 2)], 2)
                new.append(mutate(rng, crossover(rng, pop[i1], pop[i2], bounds), bounds))
            pop = new
    print("BEST", json.dumps({k: round(v, 4) for k, v in best.items()}))
    if a.apply:
        apply_genes("group9_fuzzy_controller.py", best)
        print("applied to group9_fuzzy_controller.py DEFAULT_GENES")


if __name__ == "__main__":
    main()
