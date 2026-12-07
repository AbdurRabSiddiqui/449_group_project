# Visual runner: Group 9 fuzzy controller vs test_controller or Dr. Dick's controller.
#
#   python scenario_group9_fuzzy.py              # with mines, vs test_controller
#   python scenario_group9_fuzzy.py nomines      # without mines
#   python scenario_group9_fuzzy.py scott        # vs Dr. Dick's controller
#   python scenario_group9_fuzzy.py scott 7      # ...on eval_h2h scenario #7 ("rain")
# Words and the scenario number can be combined in any order.

import contextlib
import io
import sys
import time

from kesslergame import KesslerGame, GraphicsType, Scenario

from group9_fuzzy_controller import Group9FuzzyController, Group9FuzzyControllerNoMines
from scott_dick_controller import ScottDickController
from test_controller import TestController

args = sys.argv[1:]
use_mines = "nomines" not in args
ours = Group9FuzzyController() if use_mines else Group9FuzzyControllerNoMines()
opponent = ScottDickController() if "scott" in args else TestController()
scenario_number = next((int(a) for a in args if a.isdigit()), None)

if scenario_number is not None:
    from eval_h2h import make_scenario
    scenario = make_scenario(scenario_number, 60, 3)
else:
    scenario = Scenario(
        name="Group 9 fuzzy vs test",
        num_asteroids=10,
        ship_states=[
            {"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3},
            {"position": (600, 400), "angle": 90, "lives": 3, "team": 2, "mines_remaining": 3},
        ],
        map_size=(1000, 800),
        time_limit=60,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False,
    )

game = KesslerGame(settings={"perf_tracker": True, "graphics_type": GraphicsType.Tkinter,
                             "realtime_multiplier": 1, "graphics_obj": None, "frequency": 30})
pre = time.perf_counter()
# Dr. Dick's controller prints a debug line every frame; swallow controller prints
with contextlib.redirect_stdout(io.StringIO()):
    score, _ = game.run(scenario=scenario, controllers=[ours, opponent])
print("Scenario eval time:", round(time.perf_counter() - pre, 1), "s  stop:", score.stop_reason)
for t, ctrl_name in zip(score.teams, [ours.name, opponent.name]):
    print(f"{ctrl_name}: hits={t.asteroids_hit} deaths={t.deaths} accuracy={t.accuracy:.3f} "
          f"shots={t.shots_fired} mines_left={t.mines_remaining}")
