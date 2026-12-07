# Head-to-head evaluation harness (not part of the submission).
#
# Runs controller A against controller B over a varied set of scenarios
# (random fields + structured "Thales-style" layouts), headless, in parallel.
#
# usage:
#   python eval_h2h.py A_module:A_Class B_module:B_Class [--n 30] [--solo] [--tl 60]
# examples:
#   python eval_h2h.py group9_fuzzy_controller:Group9FuzzyController test_controller:TestController
#   python eval_h2h.py group9_fuzzy_controller:Group9FuzzyController --nomines --n 60   # A with mines disabled
#   python eval_h2h.py group9_fuzzy_controller:Group9FuzzyController scott_dick_controller:ScottDickController
#   python eval_h2h.py group9_fuzzy_controller:Group9FuzzyController --genes '{"mine_hits_need": 5}' 

import argparse
import contextlib
import io
import json
import importlib
import math
import random
import time
from multiprocessing import Pool

from kesslergame import Scenario, TrainerEnvironment, GraphicsType


def _ring(cx, cy, r, n, speed, size):
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        ang = math.degrees(math.atan2(cy - y, cx - x))
        out.append({"position": (x % 1000, y % 800), "angle": ang, "speed": speed, "size": size})
    return out


def _wall(x, n, speed, angle, size, h=800):
    return [{"position": (x, (i + 0.5) * h / n), "angle": angle, "speed": speed, "size": size} for i in range(n)]


def make_scenario(idx: int, tl: float, mines: int):
    """Deterministic scenario #idx. Cycles through layout families."""
    rnd = random.Random(1000 + idx)
    fam = idx % 8
    ships = [
        {"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": mines},
        {"position": (600, 400), "angle": 90, "lives": 3, "team": 2, "mines_remaining": mines},
    ]
    kw = dict(map_size=(1000, 800), time_limit=tl, ammo_limit_multiplier=0, stop_if_no_ammo=False)
    if fam in (0, 1, 2):  # random fields of different density
        n = [10, 15, 22][fam]
        return Scenario(name=f"rand{n}_{idx}", num_asteroids=n, seed=idx, ship_states=ships, **kw)
    if fam == 3:  # closing ring around the middle
        st = _ring(500, 400, 380, rnd.choice([8, 10, 12]), rnd.uniform(25, 60), rnd.choice([2, 3]))
        return Scenario(name=f"ring_{idx}", asteroid_states=st, ship_states=ships, **kw)
    if fam == 4:  # two walls sweeping in from both sides
        sp = rnd.uniform(40, 90)
        st = _wall(30, 6, sp, 0, 3) + _wall(970, 6, sp, 180, 3)
        return Scenario(name=f"walls_{idx}", asteroid_states=st, ship_states=ships, **kw)
    if fam == 5:  # fast small debris stream + a few big rocks
        st = []
        for _ in range(14):
            st.append({"position": (rnd.uniform(0, 1000), rnd.uniform(0, 800)),
                       "angle": rnd.uniform(-30, 30), "speed": rnd.uniform(120, 180), "size": 1})
        for _ in range(4):
            st.append({"position": (rnd.uniform(0, 1000), rnd.uniform(0, 800)),
                       "angle": rnd.uniform(0, 360), "speed": rnd.uniform(10, 40), "size": 4})
        return Scenario(name=f"stream_{idx}", asteroid_states=st, ship_states=ships, **kw)
    if fam == 6:  # big slow rocks everywhere (lots of splitting debris)
        st = [{"position": (rnd.uniform(0, 1000), rnd.uniform(0, 800)), "angle": rnd.uniform(0, 360),
               "speed": rnd.uniform(5, 50), "size": 4} for _ in range(8)]
        return Scenario(name=f"bigs_{idx}", asteroid_states=st, ship_states=ships, **kw)
    # fam 7: diagonal rain from top
    st = []
    for i in range(12):
        st.append({"position": ((i * 83 + rnd.uniform(0, 40)) % 1000, 790), "angle": rnd.uniform(-110, -70),
                   "speed": rnd.uniform(50, 110), "size": rnd.choice([2, 3])})
    return Scenario(name=f"rain_{idx}", asteroid_states=st, ship_states=ships, **kw)


def _load(spec):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)


def run_one(args):
    a_spec, b_spec, idx, tl, solo, swap, mines, genes, a_kwargs = args
    A = _load(a_spec)(genes, **a_kwargs) if genes else _load(a_spec)(**a_kwargs)
    sc = make_scenario(idx, tl, mines)
    if solo:
        sc.ship_states = sc.ship_states[:1]
        ctrls = [A]
    else:
        B = _load(b_spec)()
        if swap:  # alternate starting slot to remove position bias
            sc.ship_states = [dict(s) for s in sc.ship_states]
            sc.ship_states[0]["position"], sc.ship_states[1]["position"] = (
                sc.ship_states[1]["position"], sc.ship_states[0]["position"])
        ctrls = [A, B]
    g = TrainerEnvironment(settings={"perf_tracker": True, "graphics_type": GraphicsType.NoGraphics,
                                     "frequency": 30, "prints_on": False})
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):  # silence controllers that print every frame
        score, _ = g.run(scenario=sc, controllers=ctrls)
    wall = time.perf_counter() - t0
    res = []
    for t in score.teams:
        res.append((t.asteroids_hit, t.deaths, t.accuracy, t.shots_fired, t.mean_eval_time))
    return idx, sc.name, res, float(score.sim_time), wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?", default="test_controller:TestController")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--tl", type=float, default=60)
    ap.add_argument("--mines", type=int, default=3)
    ap.add_argument("--solo", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--genes", type=str, default="", help="JSON dict passed to A's constructor")
    ap.add_argument("--nomines", action="store_true", help="construct A with use_mines=False")
    a = ap.parse_args()
    genes = json.loads(a.genes) if a.genes else None
    a_kwargs = {"use_mines": False} if a.nomines else {}
    jobs = [(a.a, a.b, i, a.tl, a.solo, i % 2 == 1, a.mines, genes, a_kwargs) for i in range(a.start, a.start + a.n)]
    t0 = time.time()
    with Pool(a.procs) as p:
        out = p.map(run_one, jobs)
    tot = [[0, 0, 0.0, 0] for _ in range(2)]
    wins = 0
    fam = {}
    evt = []
    for idx, name, res, st, wall in out:
        if not a.quiet:
            print(f"{name:12s} t={st:5.1f}s " + "  |  ".join(
                f"hits={r[0]:3d} deaths={r[1]} acc={r[2]:.2f}" for r in res))
        for k, r in enumerate(res):
            tot[k][0] += r[0]; tot[k][1] += r[1]; tot[k][2] += r[2]; tot[k][3] += 1
        evt.append(res[0][4])
        f = name.split("_")[0]
        fam.setdefault(f, [0, 0])
        fam[f][0] += res[0][0]
        if len(res) > 1:
            fam[f][1] += res[1][0]
            wins += res[0][0] > res[1][0]
    print("per-family hits (A vs B):", {k: tuple(v) for k, v in fam.items()})
    for k in range(len(res)):
        n = tot[k][3]
        print(f"{'AB'[k]}: total hits={tot[k][0]}  deaths={tot[k][1]}  mean acc={tot[k][2] / n:.3f}")
    if not a.solo:
        print(f"A won {wins}/{len(out)} games")
    print(f"A mean eval time/frame {1000 * sum(evt) / len(evt):.2f} ms   wall {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
