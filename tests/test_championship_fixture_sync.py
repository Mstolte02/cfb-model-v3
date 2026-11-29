import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.sync_championship_weekend import fixtures, P4


class FixtureSyncTests(unittest.TestCase):
    def test_confirmed_matchups_and_no_live_result_locks(self):
        meta = json.loads((ROOT / 'viz/data/teams.json').read_text())
        events = []
        for i, members in enumerate(P4.values()):
            h, a = sorted(members)
            events.append({'id': str(i), 'status': {'type': {'name': 'STATUS_IN_PROGRESS', 'completed': False}},
                           'competitions': [{'competitors': [
                               {'homeAway': 'home', 'team': {'location': h}, 'score': '35'},
                               {'homeAway': 'away', 'team': {'location': a}, 'score': '7'}]}]})
        events.append({'id': 'missing', 'status': {}, 'competitions': [{'competitors': [
            {'homeAway': 'home', 'team': {'location': 'New Mexico'}},
            {'homeAway': 'away', 'team': {'location': 'TBD'}}]}]})
        games, unresolved = fixtures(events, meta)
        self.assertEqual(len(games), 4)
        self.assertTrue(all(g['result'] is None for g in games))
        self.assertEqual(unresolved[0]['conference'], 'Mountain West')
        events[0]['status']['type'].update(name='STATUS_FINAL', completed=True)
        games, _ = fixtures(events, meta)
        self.assertEqual(games[0]['result'], 28)


if __name__ == '__main__':
    unittest.main()
