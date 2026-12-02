# Visual runner for Group 9 submission controller.

import time

from kesslergame import Scenario, KesslerGame, GraphicsType
from team_controller_group9 import TeamController  # Canvas submission file

scenario = Scenario(
    name="Group 9",
    num_asteroids=10,
    ship_states=[
        {"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3},
    ],
    map_size=(1000, 800),
    time_limit=60,
    ammo_limit_multiplier=0,
    stop_if_no_ammo=False,
)

game = KesslerGame(
    settings={
        "perf_tracker": True,
        "graphics_type": GraphicsType.Tkinter,
        "realtime_multiplier": 1,
        "graphics_obj": None,
        "frequency": 30,
    }
)

pre = time.perf_counter()
score, _ = game.run(scenario=scenario, controllers=[TeamController()])
print("Scenario eval time:", time.perf_counter() - pre)
print(score.stop_reason)
for i, t in enumerate(score.teams):
    print(
        f"Team {i}: hits={t.asteroids_hit}  deaths={t.deaths}  "
        f"shots={t.shots_fired}  accuracy={t.accuracy:.10f}  "
        f"({t.accuracy * 100:.4f}%)"
    )
