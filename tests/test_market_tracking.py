import json
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from scripts.capture_market_snapshot import (display_candidates, fetch_cfbd, fetch_espn_games, fetch_espn_lines, merge_line_feeds, flatten, implied, latest_quotes,
                                             model_probability,
                                             moneyline_research_candidate, publish_finals,
                                             quote_key, quote_payload_hash, quote_value,
                                             replay_published_results,
                                             freeze_weekly_model_snapshots,
                                             update_weekly_board, weekly_payload,
                                             fetch_espn_cfp, cfp_line_rows,
                                             postseason_week, publish_postseason)
from war_model.materialize_availability import current_rows


class MarketTrackingTests(unittest.TestCase):
    def test_espn_lines_use_home_spread_and_schedule_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule = Path(tmp) / "schedule.json"
            schedule.write_text(json.dumps([
                {"id": 1, "h": "A", "a": "B", "w": 6, "d": "2026-10-10", "n": 1},
                {"id": 2, "h": "C", "a": "D", "w": 6, "d": "2026-10-10"},
                {"id": 3, "h": "E", "a": "F", "w": 5, "d": "2026-10-01", "f": 1}]))
            quote = {"provider": {"name": "Draft Kings"},
                     "spread": -7.5,  # generic field deliberately disagrees
                     "pointSpread": {"home": {"close": {"line": "+7.5"},
                                                "open": {"line": "+6"}}},
                     "moneyline": {"home": {"close": {"odds": "+250"}},
                                   "away": {"close": {"odds": "-310"}}}}
            def fetch(url):
                self.assertIn("week=6", url)
                return {"events": [
                    {"id": "1", "date": "2026-10-10T16:00Z", "competitions": [{"odds": [quote]}]},
                    {"id": "2", "date": "2026-10-06T01:00Z", "competitions": [{"odds": [quote]}]},
                    {"id": "999", "date": "2026-10-10T16:00Z", "competitions": [{"odds": [quote]}]}]}
            rows = fetch_espn_lines(datetime(2026, 10, 6, 12, tzinfo=timezone.utc), schedule, fetch)
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["homeTeam"], rows[0]["awayTeam"]), ("A", "B"))
            self.assertTrue(rows[0]["neutralSite"])
            line = rows[0]["lines"][0]
            self.assertEqual((line["spread"], line["spreadOpen"]), (7.5, 6))
            self.assertEqual((line["homeMoneyline"], line["awayMoneyline"]), (250, -310))
            flattened = flatten(rows, "2026-10-06T12:00:00Z")
            self.assertEqual(flattened[0]["source"], "ESPN scoreboard")
            book = weekly_payload({quote_key(flattened[0]): flattened[0]})[0]["books"]["DraftKings"]
            self.assertEqual(book["retrieved_at"], "2026-10-06T12:00:00Z")

    def test_espn_merge_preserves_cfbd_fallback_and_other_books(self):
        cfbd = [{"id": 1, "lines": [
            {"provider": "Draft Kings", "spread": -3, "spreadOpen": -2,
             "homeMoneyline": -140, "awayMoneyline": 120},
            {"provider": "Bovada", "spread": -4}]},
            {"id": 2, "lines": [{"provider": "DraftKings", "spread": -7}]}]
        espn = [{"id": 1, "lines": [{"provider": "DraftKings", "spread": -3.5,
                 "homeMoneyline": None, "awayMoneyline": None, "spreadOpen": None}]}]
        merged = merge_line_feeds(cfbd, espn)
        self.assertEqual(len(merged), 2)
        self.assertEqual([l["provider"] for l in merged[0]["lines"]], ["Bovada", "DraftKings"])
        self.assertEqual(merged[0]["lines"][1]["spread"], -3.5)
        self.assertEqual(merged[0]["lines"][1]["homeMoneyline"], -140)
        self.assertEqual(cfbd[0]["lines"][0]["spread"], -3)
        self.assertEqual(merge_line_feeds(cfbd, []), cfbd)
        self.assertEqual(merge_line_feeds(None, espn)[0]["id"], 1)

    def test_espn_lines_reject_unavailable_and_other_book_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule = Path(tmp) / "schedule.json"
            schedule.write_text(json.dumps([
                {"id": 1, "h": "A", "a": "B", "w": 6, "d": "2026-10-10"}]))
            def fetch(url):
                return {"events": [{"id": "1", "date": "2026-10-10T16:00Z",
                    "competitions": [{"odds": [
                        {"provider": {"name": "Bovada"}, "spread": -3},
                        {"provider": {"name": "DraftKings"},
                         "moneyline": {"home": {"close": {"odds": "-100000"}},
                                       "away": {"close": {"odds": "NaN"}}}}]}]}]}
            self.assertEqual(fetch_espn_lines(
                datetime(2026, 10, 6, tzinfo=timezone.utc), schedule, fetch), [])
            with self.assertRaises(RuntimeError):
                fetch_espn_lines(datetime(2026, 10, 6, tzinfo=timezone.utc), schedule, lambda url: {})

    def test_locked_candidates_remain_until_kickoff_without_quote_expiry(self):
        rows = [{"start": "2026-10-11T00:00:00Z", "game_id": 1},
                {"start": "2026-10-06T19:00:00Z", "game_id": 2}]
        for day in (6, 10):
            now = datetime(2026, 10, day, 22, 45, tzinfo=timezone.utc)
            self.assertEqual([r["game_id"] for r in display_candidates(rows, now)], [1])
        self.assertEqual(display_candidates(rows, datetime(
            2026, 10, 11, tzinfo=timezone.utc)), [])

    def test_newcomer_week_zero_games_are_excluded_from_bets(self):
        rows = weekly_payload({
            (401864577, "DraftKings"): {"game_id": 401864577, "provider": "DraftKings",
                "week": 1, "start": "2026-08-29T21:30:00Z",
                "home": "North Dakota State", "away": "Jacksonville State"},
            (401866408, "DraftKings"): {"game_id": 401866408, "provider": "DraftKings",
                "week": 1, "start": "2026-08-29T22:30:00Z",
                "home": "Eastern Michigan", "away": "Sacramento State"},
            (99, "DraftKings"): {"game_id": 99, "provider": "DraftKings", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B"},
        })
        by_id = {row["id"]: row for row in rows}
        self.assertTrue(by_id[401864577]["bettingExcluded"])
        self.assertTrue(by_id[401866408]["bettingExcluded"])
        self.assertNotIn("bettingExcluded", by_id[99])

    def test_weekly_payload_preserves_neutral_site(self):
        rows = weekly_payload({
            (1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
                "neutral": True, "spread": -3},
        })
        self.assertTrue(rows[0]["neutral"])

    def test_weekly_payload_is_draftkings_only(self):
        rows = weekly_payload({
            (1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
                "spread": -3},
            (1, "Bovada"): {"game_id": 1, "provider": "Bovada", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
                "spread": -7},
            (2, "Bovada"): {"game_id": 2, "provider": "Bovada", "week": 1,
                "start": "2026-09-06T00:00:00Z", "home": "C", "away": "D",
                "spread": -2},
        })
        self.assertEqual([row["id"] for row in rows], [1])
        self.assertEqual(list(rows[0]["books"]), ["DraftKings"])
        self.assertEqual(rows[0]["books"]["DraftKings"]["spread"], -3)

    def test_weekly_payload_omits_game_totals(self):
        rows = weekly_payload({
            (1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
                "spread": -3, "overUnder": 51.5, "overUnderOpen": 50.0},
        })
        line = rows[0]["books"]["DraftKings"]
        self.assertNotIn("overUnder", line)
        self.assertNotIn("overUnderOpen", line)

    def test_week_one_results_are_locked_and_only_include_eligible_original_bets(self):
        root = Path(__file__).resolve().parents[1]
        ledger = json.loads((root / "viz/data/locked_results_2026.json").read_text())
        self.assertTrue(ledger["locked"])
        self.assertEqual(set(ledger["markets"]), {"spread", "moneyline"})
        self.assertEqual(len(ledger["bets"]), 18)
        tulsa = [b for b in ledger["bets"] if b["market"] == "moneyline"
                 and b["selection"] == "Tulsa"]
        self.assertEqual([(b["line"], b["profit_units"]) for b in tulsa], [(410, 4.1)])
        excluded = {(b["game_id"], b["market"]) for b in ledger["bets"]}
        self.assertNotIn((401864577, "spread"), excluded)     # NDSU was not rated yet
        self.assertNotIn((401864577, "moneyline"), excluded)
        self.assertNotIn((401858429, "moneyline"), excluded)  # Toledo model P <= 50%
        self.assertNotIn((401870763, "moneyline"), excluded)  # Sam Houston P <= 50%

    def test_published_ratings_cover_both_2026_fbs_newcomers(self):
        root = Path(__file__).resolve().parents[1]
        ratings = json.loads((root / "viz/data/ratings.json").read_text())
        model = json.loads((root / "viz/data/model_v4.json").read_text())
        rated = {row["team"] for row in ratings["teams"]}
        newcomers = {"Sacramento State", "North Dakota State"}
        self.assertEqual(rated, set(model["teams"]))
        self.assertTrue(newcomers <= rated)
        for snapshot in ratings.get("history", []):
            self.assertTrue(newcomers <= {row["team"] for row in snapshot["teams"]})

    def test_quote_change_identity_ignores_capture_time(self):
        raw = [{"id": 1, "week": 1, "startDate": "2026-09-01T00:00:00Z",
                "homeTeam": "A", "awayTeam": "B", "lines": [{
                    "provider": "Draft Kings", "spread": -3,
                    "homeMoneyline": -150, "awayMoneyline": 130}]}]
        a = flatten(raw, "2026-08-01T00:00:00Z")[0]
        b = flatten(raw, "2026-08-01T06:00:00Z")[0]
        self.assertEqual(quote_key(a), (1, "DraftKings"))
        self.assertEqual(quote_value(a), quote_value(b))
        self.assertEqual(latest_quotes([a, b])[(1, "DraftKings")]["captured_at"],
                         "2026-08-01T06:00:00Z")

    def test_duplicate_provider_aliases_are_collapsed_before_hashing(self):
        raw = [{"id": 1, "week": 1, "startDate": "2026-09-01T00:00:00Z",
                "homeTeam": "A", "awayTeam": "B", "lines": [
                    {"provider": "Draft Kings", "spread": None,
                     "overUnder": 52.5, "homeMoneyline": None,
                     "awayMoneyline": 130},
                    {"provider": "DraftKings", "spread": -3.5,
                     "overUnder": 52.5, "homeMoneyline": -150,
                     "awayMoneyline": 130},
                ]}]
        rows = flatten(raw, "2026-08-01T00:00:00Z")
        self.assertEqual(len(rows), 1)
        self.assertEqual(quote_key(rows[0]), (1, "DraftKings"))
        self.assertEqual(rows[0]["spread"], -3.5)
        self.assertEqual(len(quote_payload_hash(rows)), 64)

    def test_payload_hash_handles_duplicate_keys_with_null_and_numeric_values(self):
        rows = [
            {"game_id": 1, "provider": "DraftKings", "spread": None},
            {"game_id": 1, "provider": "DraftKings", "spread": -3.5},
        ]
        self.assertEqual(quote_payload_hash(rows), quote_payload_hash(list(reversed(rows))))

    def test_cfbd_fetch_retries_transient_server_error(self):
        error = urllib.error.HTTPError("https://example.test", 502, "Bad Gateway", {}, None)
        with patch("scripts.capture_market_snapshot._fetch_cfbd_once",
                   side_effect=[error, [{"id": 1}]]) as request, \
             patch("scripts.capture_market_snapshot.time.sleep") as sleep:
            self.assertEqual(fetch_cfbd("key", "/lines", {"year": 2026}), [{"id": 1}])
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_weekly_board_stays_frozen_between_monday_locks(self):
        old = [{"id": 1, "books": {"DraftKings": {"spread": -3}}}]
        odds = {"weekly": old, "sources": {"cfbd_lines": {"as_of": "old"}}}
        quotes = {(1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
            "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
            "spread": -7}}
        self.assertFalse(update_weekly_board(
            odds, quotes, "2026-09-03T16:30:00Z", False))
        self.assertEqual(odds["weekly"], old)
        self.assertEqual(odds["sources"]["cfbd_lines"]["as_of"], "old")
        self.assertEqual(odds["weekly_lock"]["locked_at"], "old")
        self.assertEqual(odds["weekly_lock"]["reason"], "pre-lock baseline")

    def test_monday_lock_replaces_board_and_records_timestamp(self):
        odds = {"weekly": [{"id": 99}], "sources": {}}
        quotes = {(1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
            "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
            "spread": -7}}
        self.assertTrue(update_weekly_board(
            odds, quotes, "2026-09-07T16:30:00Z", True))
        self.assertEqual([row["id"] for row in odds["weekly"]], [1])
        self.assertEqual(odds["weekly_lock"]["locked_at"], "2026-09-07T16:30:00Z")
        self.assertEqual(odds["weekly_lock"]["cadence"], "Monday 12:30 PM ET")

    def test_later_lock_preserves_started_game_and_refreshes_future_game(self):
        old = [
            {"id": 1, "week": 1, "start": "2026-09-05T00:00:00Z",
             "home": "A", "away": "B", "books": {"DraftKings": {"spread": -3}},
             "modelSnapshot": {"homeWinProbability": .60, "homeMargin": 3.0}},
            {"id": 2, "week": 2, "start": "2026-09-12T00:00:00Z",
             "home": "C", "away": "D", "books": {"DraftKings": {"spread": -2}},
             "modelSnapshot": {"homeWinProbability": .55, "homeMargin": 2.0}},
        ]
        odds = {"weekly": old, "sources": {}}
        quotes = {
            (1, "DraftKings"): {"game_id": 1, "provider": "DraftKings", "week": 1,
                "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
                "spread": -10},
            (2, "DraftKings"): {"game_id": 2, "provider": "DraftKings", "week": 2,
                "start": "2026-09-12T00:00:00Z", "home": "C", "away": "D",
                "spread": -7},
        }
        update_weekly_board(odds, quotes, "2026-09-07T16:30:00Z", True)
        by_id = {row["id"]: row for row in odds["weekly"]}
        self.assertEqual(by_id[1], old[0])
        self.assertEqual(by_id[2]["books"]["DraftKings"]["spread"], -7)
        self.assertNotIn("modelSnapshot", by_id[2])

    def test_model_snapshot_uses_replayed_pregame_rating_and_is_immutable(self):
        odds = {"weekly": [{"id": 1, "week": 2,
            "start": "2026-09-05T00:00:00Z", "home": "A", "away": "B",
            "books": {"DraftKings": {"spread": -3}}}]}
        model = {"teams": {"A": [1.0], "B": [-1.0]},
            "logistic": {"coef": [.5], "hfa": .2, "intercept": 0},
            "margin": {"coef": [3.0], "hfa": 2.0, "intercept": 0,
                       "sigma": 10},
            "ens_w": .5, "probability_scale": 1.0,
            "dynamic": {"blend": 1.0, "ratings": {"A": 9.0, "B": -9.0}}}
        ratings = {"teams": [{"team": "A", "power": .99},
                              {"team": "B", "power": .01}],
            "history": [
                {"week": 0, "teams": [{"team": "A", "power": .60},
                                       {"team": "B", "power": .40}]},
                {"week": 1, "teams": [{"team": "A", "power": .65},
                                       {"team": "B", "power": .35}]},
            ],
            "game_history": [{"id": 1, "week": 2, "p_home": .61}]}
        self.assertEqual(freeze_weekly_model_snapshots(
            odds, model, ratings, "2026-09-06T00:00:00Z"), 1)
        frozen = dict(odds["weekly"][0]["modelSnapshot"])
        self.assertEqual(frozen["homeWinProbability"], .61)
        self.assertEqual((frozen["homePower"], frozen["awayPower"]), (.65, .35))
        model["dynamic"]["ratings"] = {"A": -9.0, "B": 9.0}
        self.assertEqual(freeze_weekly_model_snapshots(
            odds, model, ratings, "2026-09-07T00:00:00Z"), 0)
        self.assertEqual(odds["weekly"][0]["modelSnapshot"], frozen)

    def test_postseason_weeks_follow_the_calendar_week_played(self):
        # ET Tuesday-to-Monday weeks continuing from week 15 (Army-Navy).
        self.assertEqual(postseason_week("2026-12-13T00:30Z"), 15)
        self.assertEqual(postseason_week("2026-12-19T01:00Z"), 16)  # Fri 18 Dec ET
        self.assertEqual(postseason_week("2026-12-20T00:30Z"), 16)  # Sat 19 Dec ET
        self.assertEqual(postseason_week("2026-12-31T00:30Z"), 18)  # Wed 30 Dec ET
        self.assertEqual(postseason_week("2027-01-02T01:00Z"), 18)  # Fri 1 Jan ET
        self.assertEqual(postseason_week("2027-01-15T00:30Z"), 20)
        self.assertEqual(postseason_week("2027-01-26T00:30Z"), 21)  # Mon 25 Jan ET

    def test_cfp_feed_keeps_playoff_games_only_with_scores_and_draftkings(self):
        def event(eid, date, headline, home, away, status="STATUS_SCHEDULED",
                  hs="0", as_="0", odds=None, neutral=True):
            return {"id": eid, "date": date, "competitions": [{
                "notes": [{"headline": headline}], "neutralSite": neutral,
                "status": {"type": {"name": status,
                                    "completed": status == "STATUS_FINAL"}},
                "competitors": [
                    {"homeAway": "home", "score": hs, "team": {"location": home}},
                    {"homeAway": "away", "score": as_, "team": {"location": away}}],
                "odds": odds or []}]}
        dk = {"provider": {"name": "DraftKings"},
              "pointSpread": {"home": {"close": {"line": "-9.5"}, "open": {"line": "-8"}}},
              "moneyline": {"home": {"close": {"odds": "-380"}},
                            "away": {"close": {"odds": "+300"}}}}
        payload = {"events": [
            event("1", "2026-12-19T01:00Z", "College Football Playoff First Round Game",
                  "BYU", "Indiana", "STATUS_FINAL", "31", "21", neutral=False),
            event("2", "2027-01-01T17:00Z",
                  "College Football Playoff Quarterfinal at the Goodyear Cotton Bowl Classic",
                  "Notre Dame", "Iowa", odds=[dk]),
            event("3", "2026-12-30T16:30Z", "TaxSlayer Gator Bowl", "Auburn", "Louisville",
                  odds=[dk]),
            event("4", "2027-01-15T00:30Z", "College Football Playoff Semifinal", "TBD", "TBD")]}
        def fetch(url):
            self.assertIn("seasontype=3", url)
            self.assertIn("week=999", url)
            return payload
        known = {"BYU", "Indiana", "Notre Dame", "Iowa", "Auburn", "Louisville"}
        now = datetime(2026, 12, 20, 22, tzinfo=timezone.utc)
        games = fetch_espn_cfp(now, known, fetch)
        self.assertEqual([g["id"] for g in games], [1, 2])  # no bowl, no TBD
        r1, qf = games
        self.assertEqual((r1["week"], r1["cfpRound"], r1["completed"],
                          r1["homePoints"], r1["awayPoints"], r1["neutralSite"]),
                         (16, "R1", True, 31, 21, False))
        self.assertEqual((qf["week"], qf["cfpRound"], qf["line"]["spread"],
                          qf["line"]["homeMoneyline"]), (18, "QF", -9.5, -380))
        rows = cfp_line_rows(games, now)
        self.assertEqual([r["id"] for r in rows], [2])
        flat = flatten(rows, "2026-12-20T22:00:00Z")
        board = weekly_payload({quote_key(r): r for r in flat})
        self.assertEqual((board[0]["week"], board[0]["seasonType"], board[0]["cfpRound"]),
                         (18, "postseason", "QF"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "postseason.json"
            self.assertEqual(publish_postseason(games, path), 2)
            self.assertEqual(publish_postseason(games, path), 0)
            # A final, once written, survives a later payload without the score.
            publish_postseason([{**r1, "completed": False, "homePoints": None,
                                 "awayPoints": None}], path)
            row = json.loads(path.read_text())["games"][0]
            self.assertEqual((row["st"], row["w"], row["r"], row["f"], row["hp"], row["ap"]),
                             ("postseason", 16, "R1", 1, 31, 21))

    def test_snapshot_skips_text_ids_and_uses_postseason_slate(self):
        odds = {"weekly": [
            {"id": "cfp-hand-entered", "week": 16, "start": "2026-12-19T00:00:00Z",
             "home": "A", "away": "B", "books": {"DraftKings": {"spread": -3}}},
            {"id": 7, "week": 16, "seasonType": "postseason", "cfpRound": "R1",
             "start": "2026-12-19T00:00:00Z", "home": "A", "away": "B",
             "books": {"DraftKings": {"spread": -3}}}]}
        model = {"teams": {"A": [1.0], "B": [-1.0]},
            "logistic": {"coef": [.5], "hfa": .2, "intercept": 0},
            "margin": {"coef": [3.0], "hfa": 2.0, "intercept": 0, "sigma": 10},
            "ens_w": .5, "probability_scale": 1.0,
            "dynamic": {"blend": 1.0, "ratings": {"A": 9.0, "B": -9.0}}}
        ratings = {"teams": [{"team": "A", "power": .99}, {"team": "B", "power": .01}],
            "history": [
                {"week": 15, "teams": [{"team": "A", "power": .65},
                                        {"team": "B", "power": .35}]},
                {"week": 116, "teams": [{"team": "A", "power": .70},
                                         {"team": "B", "power": .30}]}],
            "game_history": [{"id": 7, "week": 16, "season_type": "postseason",
                              "p_home": .58}]}
        self.assertEqual(freeze_weekly_model_snapshots(
            odds, model, ratings, "2026-12-20T00:00:00Z"), 1)
        self.assertNotIn("modelSnapshot", odds["weekly"][0])
        snap = odds["weekly"][1]["modelSnapshot"]
        self.assertEqual(snap["homeWinProbability"], .58)
        # Start-of-slate power: the week-15 table, not the table after the round.
        self.assertEqual((snap["homePower"], snap["awayPower"]), (.65, .35))

    def test_unplayed_game_does_not_read_same_week_result(self):
        odds = {"weekly": [{"id": 1, "week": 2,
            "start": "2026-09-06T20:00:00Z", "home": "A", "away": "B",
            "books": {"DraftKings": {"spread": -3}}}]}
        model = {"teams": {"A": [0.0], "B": [0.0], "C": [0.0]},
            "logistic": {"coef": [0.0], "hfa": 0.0, "intercept": 0.0},
            "margin": {"coef": [0.0], "hfa": 0.0, "intercept": 0.0,
                       "sigma": 10.0},
            "ens_w": 1.0, "probability_scale": 1.0,
            "dynamic": {"blend": 1.0,
                "preseason_ratings": {"A": 0.0, "B": 0.0, "C": 0.0},
                # Current state already contains a Week 2 result involving A.
                "ratings": {"A": 5.0, "B": 0.0, "C": -5.0}}}
        ratings = {"teams": [{"team": "A", "power": .99},
                              {"team": "B", "power": .50}],
            "history": [{"week": 1, "teams": [
                {"team": "A", "power": .50}, {"team": "B", "power": .50}]}],
            "game_history": [{"id": 99, "week": 2, "home": "A", "away": "C",
                              "home_rating_delta": 5.0, "p_home": .50}]}
        freeze_weekly_model_snapshots(
            odds, model, ratings, "2026-09-06T18:00:00Z")
        self.assertEqual(odds["weekly"][0]["modelSnapshot"][
            "homeWinProbability"], .5)

    def test_removed_quote_tombstone_does_not_remain_current(self):
        row = {"game_id": 1, "provider": "Bovada", "captured_at": "2026-08-01T00:00:00Z"}
        row.update({k: None for k in ("spread", "spreadOpen", "overUnder",
                                      "overUnderOpen", "homeMoneyline", "awayMoneyline")})
        live = {**row, "spread": -3}
        gone = {**row, "captured_at": "2026-08-02T00:00:00Z", "removed": True}
        self.assertEqual(latest_quotes([live, gone]), {})
        self.assertTrue(latest_quotes([live, gone], include_removed=True)[
            (1, "Bovada")]["removed"])

    def test_american_implied_probability(self):
        self.assertAlmostEqual(implied(200), 1/3)
        self.assertAlmostEqual(implied(-200), 2/3)

    def test_moneyline_candidate_must_be_more_likely_than_not(self):
        self.assertFalse(moneyline_research_candidate(.48, .25))
        self.assertFalse(moneyline_research_candidate(.50, .25))
        self.assertFalse(moneyline_research_candidate(.51, .32))
        self.assertTrue(moneyline_research_candidate(.51, .31))

    def test_model_probability_is_reciprocal_on_neutral_field(self):
        model = {"teams": {"A": [1.0], "B": [-1.0]},
                 "logistic": {"coef": [.5], "hfa": .2, "intercept": 0},
                 "margin": {"coef": [3.0], "hfa": 2.0, "intercept": 0, "sigma": 10},
                 "ens_w": .5, "probability_scale": 1.0, "dynamic": {}}
        p = model_probability(model, "A", "B", True)
        q = model_probability(model, "B", "A", True)
        self.assertAlmostEqual(p+q, 1.0, places=12)

    def test_publish_finals_only_writes_completed_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule = Path(tmp) / "schedule.json"
            schedule.write_text(json.dumps([
                {"id": 1, "h": "UNLV", "a": "Memphis"},
                {"id": 2, "h": "A", "a": "B"},
            ]))
            changed = publish_finals([
                {"id": 1, "completed": True, "homePoints": 21, "awayPoints": 27},
                {"id": 2, "completed": False, "homePoints": 7, "awayPoints": 3},
            ], schedule)
            rows = json.loads(schedule.read_text())
            self.assertEqual(changed, 1)
            self.assertEqual(rows[0], {
                "id": 1, "h": "UNLV", "a": "Memphis", "f": 1, "hp": 21, "ap": 27})
            self.assertNotIn("f", rows[1])

    def test_espn_scores_arrive_in_cfbd_shape_with_our_team_names(self):
        def event(game_id, home, away, name, completed):
            return {"id": str(game_id), "date": "2026-09-25T23:00Z", "competitions": [{
                "status": {"type": {"name": name, "completed": completed}},
                "competitors": [
                    {"homeAway": "home", "score": home, "team": {"location": "ESPN name"}},
                    {"homeAway": "away", "score": away, "team": {"location": "ESPN name"}}]}]}
        requested = []

        def fetch(url):
            requested.append(url)
            return {"events": [event(1, "24", "20", "STATUS_FINAL", True),
                               event(2, "7", "3", "STATUS_IN_PROGRESS", False),
                               event(99, "1", "0", "STATUS_FINAL", True)]}
        with tempfile.TemporaryDirectory() as tmp:
            schedule = Path(tmp) / "schedule.json"
            schedule.write_text(json.dumps([
                {"id": 1, "h": "UAB", "a": "Navy", "w": 4, "d": "2026-09-25"},
                {"id": 2, "h": "A", "a": "B", "w": 4, "d": "2026-09-26"},
                {"id": 3, "h": "C", "a": "D", "w": 9, "d": "2026-10-24"},
            ]))
            now = datetime(2026, 9, 26, 12, tzinfo=timezone.utc)
            games = fetch_espn_games(now, schedule, fetch=fetch)
            # Week 9 is weeks away, so only week 4 is requested.
            self.assertEqual(len(requested), 1)
            self.assertIn("week=4", requested[0])
            by_id = {g["id"]: g for g in games}
            self.assertEqual(set(by_id), {1, 2})  # event 99 is not on our schedule
            self.assertEqual(by_id[1], {
                "id": 1, "week": 4, "seasonType": "regular",
                "startDate": "2026-09-25T23:00Z", "homeTeam": "UAB", "awayTeam": "Navy",
                "completed": True, "homePoints": 24, "awayPoints": 20})
            self.assertFalse(by_id[2]["completed"])
            self.assertIsNone(by_id[2]["homePoints"])
            self.assertEqual(publish_finals(games, schedule), 1)
            rows = json.loads(schedule.read_text())
            self.assertEqual((rows[0]["f"], rows[0]["hp"], rows[0]["ap"]), (1, 24, 20))
            self.assertNotIn("f", rows[1])

    def test_results_publish_when_the_line_fetch_fails(self):
        import scripts.capture_market_snapshot as cms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "ledger"
            quotes, checks = ledger / "lines.jsonl", ledger / "checks.jsonl"
            ledger.mkdir()
            prior = {"captured_at": "2026-09-22T00:00:00Z", "game_id": 1,
                     "provider": "DraftKings", "spread": -3, "spreadOpen": -3,
                     "homeMoneyline": -150, "awayMoneyline": 130}
            quotes.write_text(json.dumps(prior) + "\n")
            checks.write_text(json.dumps({"checked_at": "2026-09-22T00:00:00Z"}) + "\n")
            odds = root / "odds.json"
            odds.write_text(json.dumps({"weekly": [{"id": 1}], "markets": {}, "sources": {}}))
            model = root / "model.json"
            model.write_text(json.dumps({"teams": {}}))
            paths = {"LEDGER_DIR": ledger, "QUOTES": quotes, "CHECKS": checks,
                     "ENTRIES": ledger / "w.jsonl", "SETTLEMENTS": ledger / "s.jsonl",
                     "STATUS": ledger / "status.json", "ODDS": odds, "MODEL": model,
                     "TRACKING": root / "tracking.json",
                     "HISTORICAL": root / "missing.json", "RATINGS": root / "missing.json"}
            games = [{"id": 1, "completed": True, "homePoints": 24, "awayPoints": 20}]
            with patch.multiple(cms, **paths), \
                 patch.object(cms, "publish_finals", return_value=1) as finals, \
                 patch.object(cms, "replay_published_results", return_value=0), \
                 patch.object(cms, "freeze_weekly_model_snapshots", return_value=0):
                tracking = cms.run(None, datetime(2026, 9, 26, tzinfo=timezone.utc),
                                   games, lock_weekly_board=True)
            finals.assert_called_once_with(games)
            # No tombstones, no failed check logged, no board lock on stale quotes.
            self.assertEqual(quotes.read_text().count("\n"), 1)
            self.assertEqual(checks.read_text().count("\n"), 1)
            self.assertFalse((ledger / "status.json").exists())
            self.assertFalse(tracking["weekly_board_updated_this_check"])
            self.assertFalse(tracking["lines_checked_this_check"])
            self.assertEqual(tracking["final_scores_published_this_check"], 1)
            self.assertEqual(json.loads(odds.read_text())["weekly"], [{"id": 1}])

    def test_completed_results_replay_is_idempotent_and_exports_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schedule = root / "schedule.json"
            model_path = root / "model.json"
            ratings_path = root / "ratings.json"
            teams_path = root / "teams.json"
            playoff_path = root / "playoff.json"
            schedule.write_text(json.dumps([
                {"h": "A", "a": "C", "w": 1, "n": 0, "f": 1, "hp": 7, "ap": 35},
                {"h": "B", "a": "A", "w": 1, "n": 0},
            ]))
            model_path.write_text(json.dumps({
                "features": ["x"], "teams": {"A": [1.0], "B": [0.0], "C": [-1.0]},
                "logistic": {"coef": [1.0], "hfa": 0.2, "intercept": 0.0},
                "margin": {"coef": [4.0], "hfa": 2.0, "intercept": 0.0, "sigma": 10.0},
                "ens_w": 0.5, "probability_scale": 1.0,
                "dynamic": {"blend": 1.0, "k": 2.0,
                            "ratings": {"A": 1.0, "B": 0.0, "C": -1.0}},
            }))
            ratings_path.write_text(json.dumps({"season": 2026, "teams": [
                {"rank": 1, "team": "A", "power": .7, "vs_average": .7},
                {"rank": 2, "team": "B", "power": .5, "vs_average": .5},
            ]}))
            teams_path.write_text(json.dumps({"C": {"conference": "New League"}}))
            playoff_path.write_text(json.dumps({"teams": [{
                "team": "C", "conference": "New League", "avg_wins": 4.5,
                "avg_losses": 7.5, "conf_champ": .01, "playoff": 0.0,
            }]}))

            self.assertEqual(replay_published_results(
                schedule, model_path, ratings_path, teams_path, playoff_path), 1)
            first_model = model_path.read_text()
            first_ratings = ratings_path.read_text()
            payload = json.loads(first_ratings)
            event = payload["game_history"][0]
            self.assertEqual((event["home_score"], event["away_score"]), (7, 35))
            self.assertAlmostEqual(event["p_home"], 1 / (1 + __import__('math').exp(-2.2)))
            self.assertAlmostEqual(event["home_rating_delta"], -5.0)
            self.assertEqual([s["label"] for s in payload["history"]],
                             ["Preseason", "Week 1 to date"])
            self.assertEqual(payload["history"][-1]["completed_games"], 1)
            self.assertEqual(len(payload["teams"]), 3)
            newcomer = next(row for row in payload["teams"] if row["team"] == "C")
            self.assertEqual(newcomer["conference"], "New League")
            self.assertEqual(newcomer["avg_wins"], 4.5)
            self.assertGreater(json.loads(first_model)["dynamic"]["ratings"]["C"], -1.0)
            self.assertAlmostEqual(
                json.loads(first_model)["dynamic"]["ratings"]["C"], 4.0)
            self.assertEqual(json.loads(first_model)["dynamic"]["update_rule"],
                             "robust_margin_residual_v1")

            self.assertEqual(replay_published_results(
                schedule, model_path, ratings_path, teams_path, playoff_path), 1)
            self.assertEqual(model_path.read_text(), first_model)
            self.assertEqual(ratings_path.read_text(), first_ratings)

    def test_availability_events_materialize_latest_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            path.write_text("event_id,observed_at,team,player,status,note\n"
                            "1,2026-08-01T00:00:00Z,A,P,out,hurt\n"
                            "2,2026-08-02T00:00:00Z,A,P,clear,returned\n")
            self.assertEqual(current_rows(path), [])


if __name__ == "__main__":
    unittest.main()
