# Visual runner: Group 9 fuzzy controller vs the baseline test_controller.
#
#   python scenario_group9_fuzzy.py            # with mines
#   python scenario_group9_fuzzy.py nomines    # without mines
#   python scenario_group9_fuzzy.py nomines 7  # pick an eval_h2h scenario (#7 = "rain")

import sys
import time

from kesslergame import KesslerGame, GraphicsType, Scenario

from group9_fuzzy_controller import Group9FuzzyController, Group9FuzzyControllerNoMines
from test_controller import TestController

use_mines = not (len(sys.argv) > 1 and sys.argv[1] == "nomines")
ours = Group9FuzzyController() if use_mines else Group9FuzzyControllerNoMines()

if len(sys.argv) > 2:
    from eval_h2h import make_scenario
    scenario = make_scenario(int(sys.argv[2]), 60, 3)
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
score, _ = game.run(scenario=scenario, controllers=[ours, TestController()])
print("Scenario eval time:", round(time.perf_counter() - pre, 1), "s  stop:", score.stop_reason)
for t in score.teams:
    print(f"{t.team_name}: hits={t.asteroids_hit} deaths={t.deaths} accuracy={t.accuracy:.3f} "
          f"shots={t.shots_fired} mines_left={t.mines_remaining}")
