import unittest

import numpy as np
import pandas as pd

from scripts.forecast_pivot import lag_similarity, select, representations, R, CURRENT


class PivotTests(unittest.TestCase):
    def test_selection_weights_forecasts_and_ignores_later_years(self):
        scores = [dict(year=y, model="m", setting=k, loss=loss, count=n)
                  for y, n, losses in [(2016, 2, [0, 4]), (2017, 10, [10, 0]), (2018, 2, [0, 30])]
                  for k, loss in enumerate(losses)]
        self.assertEqual(select(scores, 2018)["m"], 1)
        with self.assertRaises(ValueError):
            select(scores[2:], 2018)

    def test_axis_sign_and_late_games(self):
        axis = np.array([.5, .5, -.5, -.5])
        games = np.arange(2, 8)
        np.testing.assert_allclose(lag_similarity(games, axis), [.25, -.25, .25, 0, 0, 0])
        np.testing.assert_allclose(lag_similarity(games, axis), lag_similarity(games, -axis))

    def test_future_games_cannot_change_learned_features(self):
        rng = np.random.default_rng(4241)
        rows = []
        for s in range(4):
            for team in [0, 1]:
                for game in range(1, 5):
                    rows.append(dict(series_id=s, defending_team_id=team,
                                     season_start=2016+s, season=str(s), game_number=game,
                                     defending_team_name=str(team), opponent_name=str(1-team),
                                     current_neutral_site=False,
                                     current_defending_home_court=(game <= 2) == bool(team),
                                     **dict(zip(R, rng.dirichlet(np.ones(5))))))
        games = pd.DataFrame(rows)
        x = games[R].iloc[:4].copy()
        x[CURRENT] = x[R]
        x["next_game_number"] = [2, 3, 4, 5]
        before = representations(games, x, R, .2, 2019, [])
        games.loc[games.season_start == 2019, R] = np.nan
        after = representations(games, x, R, .2, 2019, [])
        for a, b in zip(before, after):
            np.testing.assert_allclose(a, b)
