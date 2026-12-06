import json
import unittest

from scripts.simulate_official_playoff import DATA, bracket_games, simulate, validate


class OfficialPlayoffTest(unittest.TestCase):
    def setUp(self):
        self.official = json.loads((DATA / 'cfp_bracket_2026.json').read_text())
        self.seeds = self.official['seeds']

    def test_field_matches_final_poll_and_g6_exception(self):
        poll = json.loads((DATA / 'cfp_rankings.json').read_text())
        model = json.loads((DATA / 'model_v4.json').read_text())
        validate(self.official, model, poll)
        self.assertEqual(self.seeds[:4], ['Georgia', 'Utah', 'Notre Dame', 'Wake Forest'])
        self.assertEqual(self.seeds[11], 'Boise State')
        self.assertEqual([g['site'] for g in bracket_games(self.seeds)[:4]],
                         ['BYU', 'Texas', 'Tennessee', 'Miami'])

    def test_only_postseason_outcomes_vary(self):
        odds = simulate(self.seeds, lambda a, b, home: 0.5, draws=20000)
        self.assertEqual(sum(r['champ'] for r in odds.values()), 1)
        for team in self.seeds[:4]:
            self.assertEqual(odds[team]['qf'], 1)
        for team in self.seeds[4:]:
            self.assertTrue(.48 < odds[team]['qf'] < .52)
        self.assertAlmostEqual(sum(r['sf'] for r in odds.values()), 4)
        self.assertAlmostEqual(sum(r['final'] for r in odds.values()), 2)


if __name__ == '__main__':
    unittest.main()
