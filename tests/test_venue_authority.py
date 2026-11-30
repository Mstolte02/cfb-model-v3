import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import capture_market_snapshot as C


class VenueAuthorityTests(unittest.TestCase):
    def test_fixture_overrides_missing_or_false_quote_flag(self):
        venues = {123: ('Georgia', 'Texas', True), 456: ('Liberty', 'Jacksonville State', False)}
        raw = [{'id': i, 'homeTeam': h, 'awayTeam': a, 'neutralSite': False,
                'lines': [{'provider': 'DraftKings', 'homeMoneyline': -150, 'awayMoneyline': 130}]}
               for i, h, a in [(123, 'Georgia', 'Texas'), (456, 'Liberty', 'Jacksonville State')]]
        with patch.object(C, 'confirmed_venues', return_value=venues):
            rows = C.flatten(raw, '2026-11-30T12:00:00Z')
            self.assertEqual([r['neutral'] for r in rows], [True, False])
            # Historical observations retain their raw flags; display reconstruction corrects them.
            rows[0]['neutral'] = False
            board = C.weekly_payload(C.latest_quotes(rows))
            self.assertEqual([r['neutral'] for r in board], [True, False])
            self.assertFalse(rows[0]['neutral'])

    def test_identity_and_unknown_fallback(self):
        venues = {123: ('Georgia', 'Texas', True)}
        self.assertFalse(C.fixture_neutral(venues, 123, 'Texas', 'Georgia', False))
        self.assertTrue(C.fixture_neutral(venues, 999, 'A', 'B', True))

    def test_championship_metadata_wins_over_stale_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule, titles = Path(tmp)/'s.json', Path(tmp)/'c.json'
            schedule.write_text(json.dumps([{'id':123,'h':'Georgia','a':'Texas','n':0}]))
            titles.write_text(json.dumps({'games':[{'id':'123','home_team':'Georgia','away_team':'Texas','neutral':1}]}))
            self.assertEqual(C.confirmed_venues(schedule, titles)[123], ('Georgia','Texas',True))


if __name__ == '__main__':
    unittest.main()
