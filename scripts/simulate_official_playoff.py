"""Simulate the announced CFP field with the published live matchup model.

Only the eleven playoff games vary. Selection, seeding, byes and prior results
are fixed. Run with: python3 scripts/simulate_official_playoff.py [draws]
"""
from __future__ import annotations

import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from scripts.ensemble_replay import probability
except ImportError:
    from ensemble_replay import probability

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "viz" / "data"
FEEDS = {"4": [0], "5": [1], "6": [2], "7": [3],
         "8": [4, 5], "9": [7, 6], "10": [8, 9]}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def validate(bracket, model, poll):
    seeds = bracket["seeds"]
    if bracket["season"] != poll["season"] or len(seeds) != 12 or len(set(seeds)) != 12:
        raise ValueError("Official field must contain twelve distinct teams for the final poll season")
    if any(team not in model["ensemble"]["state"]["ratings"][model["ensemble"]["members"][0]["name"]]
           for team in seeds):
        raise ValueError("Official field includes a team without a live rating")
    ranks = {r["team"]: r["rank"] for r in poll["rankings"]}
    if any(ranks.get(team) != i for i, team in enumerate(seeds[:11], 1)):
        raise ValueError("Official seeds no longer match the final CFP ranking")
    if len(set(bracket["auto_bids"])) != len(bracket["auto_bids"]) or not set(bracket["auto_bids"]) <= set(seeds):
        raise ValueError("Automatic bids must be distinct field members")


def simulate(seeds, win_probability, draws=20000, seed=20261206):
    if draws <= 0:
        raise ValueError("Draw count must be positive")
    rng = random.Random(seed)
    counts = {team: {"qf": 0, "sf": 0, "final": 0, "champ": 0} for team in seeds}
    pair_probabilities = {}

    def play(a, b, home=False):
        key = (a, b, home)
        if key not in pair_probabilities:
            p = win_probability(a, b, home)
            if p is None or not math.isfinite(p) or not 0 < p < 1:
                raise ValueError(f"No usable matchup probability for {a} vs {b}")
            pair_probabilities[key] = p
        return a if rng.random() < pair_probabilities[key] else b

    for _ in range(draws):
        # The four home games are 8/9, 5/12, 6/11 and 7/10.
        first = [play(seeds[7], seeds[8], True), play(seeds[4], seeds[11], True),
                 play(seeds[5], seeds[10], True), play(seeds[6], seeds[9], True)]
        for team in first + seeds[:4]:
            counts[team]["qf"] += 1
        quarters = [play(seeds[0], first[0]), play(seeds[3], first[1]),
                    play(seeds[2], first[2]), play(seeds[1], first[3])]
        for team in quarters:
            counts[team]["sf"] += 1
        semifinals = [play(quarters[0], quarters[1]), play(quarters[3], quarters[2])]
        for team in semifinals:
            counts[team]["final"] += 1
        counts[play(*semifinals)]["champ"] += 1
    return {team: {k: v / draws for k, v in rounds.items()} for team, rounds in counts.items()}


def bracket_games(seeds):
    def game(round_name, top=None, bottom=None, site=None):
        return {"round": round_name, "top": top, "bottom": bottom, "site": site}

    return [game("R1", seeds[7], seeds[8], seeds[7]),
            game("R1", seeds[4], seeds[11], seeds[4]),
            game("R1", seeds[5], seeds[10], seeds[5]),
            game("R1", seeds[6], seeds[9], seeds[6]),
            game("QF", seeds[0]), game("QF", seeds[3]),
            game("QF", seeds[2]), game("QF", seeds[1]),
            game("SF"), game("SF"), game("F")]


def export(draws=20000):
    official, poll, model, out = (load(name) for name in (
        "cfp_bracket_2026.json", "cfp_rankings.json", "model_v4.json", "playoff_current.json"))
    validate(official, model, poll)
    seeds = official["seeds"]
    ratings = model["ensemble"]
    def win(a, b, home):
        return probability(ratings, ratings["state"], a, b, float(home))
    odds = simulate(seeds, win, draws)
    rank = {r["team"]: r["rank"] for r in poll["rankings"]}
    for row in out["teams"]:
        team = row["team"]
        field = team in seeds
        i = seeds.index(team) if field else None
        row["playoff"] = float(field)
        row["bye"] = float(field and i < 4)
        for stage in ("qf", "sf", "final", "champ"):
            row[stage] = odds[team][stage] if field else 0.0
        row["seeds"] = [float(field and i == index) for index in range(12)]
        row["seed_outlooks"] = [({"samples": draws, "score": None,
                                 "wins": row["avg_wins"], "losses": row["avg_losses"],
                                 "conf_champ": row["conf_champ"]} if field and i == index else None)
                                for index in range(12)]
        row["current_cfp_rank"] = rank.get(team)
        row["projected_rank"] = rank.get(team, 26 if team == "Boise State" else row.get("projected_rank"))
        row["predicted_resume_score"] = 31 - rank[team] if team in rank else row.get("predicted_resume_score")
        row.pop("resume_score_parts", None)
        row.pop("score_parts", None)
        row["g6_bid"] = float(team == "Boise State")
        row["wins_in"] = row["avg_wins"] if field else None
        row["wins_out"] = None if field else row["avg_wins"]
        if team in official.get("records", {}):
            row["avg_wins"], row["avg_losses"] = official["records"][team]
            if field:
                row["wins_in"] = row["avg_wins"]

    out["n_sims"] = draws
    out["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["simulation_scope"] = "official-bracket-playoffs"
    out["postseason_simulated"] = True
    out["locked"] = True
    out["engine"] = "Official CFP seeds and fixed bracket + published v5 live ensemble playoff draws"
    out["basis"] = f"{draws:,} playoff simulations; official field, seeds, byes and first-round sites fixed; no selection or conference games simulated"
    out["committee_anchor"] = {"released": official["released"], "games_through": poll["games_through"],
                               "source_url": official["source_url"], "method": "Official Selection Day bracket"}
    out["committee_proxy"] = "Final CFP selection and seeding are official; matchup results use the live football model."
    out["conference_method"] = "Conference championships are final. The CFP field and seeding are official."
    out["bracket"] = {"seeds": seeds, "auto_bids": official["auto_bids"],
                      "selection_method": "Official 2026-27 CFP field and fixed bracket; postseason outcomes simulated",
                      "projection_type": "official-bracket",
                      "source_url": official["source_url"], "games": bracket_games(seeds), "feeds": FEEDS,
                      "committee_rankings": [dict(team=team, rank=rank[team],
                                                  wins=next(r["avg_wins"] for r in out["teams"] if r["team"] == team),
                                                  losses=next(r["avg_losses"] for r in out["teams"] if r["team"] == team))
                                             for team in seeds if team in rank]}
    out["game_impacts"] = None
    out["record_odds"] = None
    out["win_dist"] = None
    (DATA / "playoff_current.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Official CFP field locked; {draws:,} playoff draws; top title odds: " +
          ", ".join(f"{team} {odds[team]['champ']:.1%}" for team in
                    sorted(seeds, key=lambda t: odds[t]["champ"], reverse=True)[:4]))


if __name__ == "__main__":
    export(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
