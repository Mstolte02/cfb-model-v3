"""Capture timestamped, append-only 2026 multi-book line history.

CFBD exposes provider/open/current prices but does not timestamp each quote.  The only
timestamp asserted here is ours: when this process successfully retrieved the payload.
Every successful check is recorded; quote events are appended only when a provider's
price changes.  A line becomes a qualified "close" only when a successful check was
captured within six hours before kickoff.

The script is stdlib-only so GitHub Actions can run it without installing the model.
It also publishes the latest board and a forward-validation payload for the website.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:  # imported as scripts.capture_market_snapshot by the exporter and the tests
    from scripts import ensemble_replay as ER
except ImportError:  # run directly as scripts/capture_market_snapshot.py in CI
    import ensemble_replay as ER

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2026
BASE = "https://api.collegefootballdata.com"
ESPN_SCOREBOARD = ("https://site.api.espn.com/apis/site/v2/sports/football/"
                   "college-football/scoreboard")
LEDGER_DIR = ROOT / "data" / "market_snapshots"
QUOTES = LEDGER_DIR / f"lines_{YEAR}.jsonl"
CHECKS = LEDGER_DIR / f"checks_{YEAR}.jsonl"
ENTRIES = LEDGER_DIR / f"watchlist_{YEAR}.jsonl"
SETTLEMENTS = LEDGER_DIR / f"settlements_{YEAR}.jsonl"
STATUS = LEDGER_DIR / "status.json"
ODDS = ROOT / "viz" / "data" / "odds.json"
TRACKING = ROOT / "viz" / "data" / "market_tracking.json"
SCHEDULE = ROOT / "viz" / "data" / "schedule.json"
# CFP games only (no bowls), numbered by the calendar week they are played in.
POSTSEASON = ROOT / "viz" / "data" / "postseason.json"
# Tuesday that opens week 15 (Army-Navy, 12 December 2026). Postseason weeks count on
# from here in whole Tuesday-to-Monday weeks.
POSTSEASON_WEEK_ANCHOR = (date(2026, 12, 8), 15)
CFP_ROUNDS = (("first round", "R1"), ("quarterfinal", "QF"), ("semifinal", "SF"),
              ("national championship", "F"))
MODEL = ROOT / "viz" / "data" / "model_v4.json"
RATINGS = ROOT / "viz" / "data" / "ratings.json"
TEAMS = ROOT / "viz" / "data" / "teams.json"
PLAYOFF = ROOT / "viz" / "data" / "playoff_current.json"
HISTORICAL = ROOT / "audit" / "book_shopping_backtest.json"
AVAILABILITY = ROOT / "war_model" / "availability_events_2026.csv"
# Per-team game advanced stats, the current-form input of the v5 live ensemble.
FORM = ROOT / "data" / "live" / f"game_advanced_{YEAR}.json"
# PFF season-to-date offence/defence composites per cutoff week (v5.1).
PFF_FORM = ROOT / "data" / "live" / f"pff_form_{YEAR}.json"
# v5.2 in-season player WAR by team and cut. Built on Mark's machine by
# scripts/update_inseason_war.py (it needs the local PFF files); the capture only
# reads it. Missing file = the PFF stack, i.e. v5.1.
WAR_TEAM = ROOT / "data" / "live" / f"inseason_war_team_{YEAR}.json"

PROVIDER_ALIAS = {"Draft Kings": "DraftKings"}
BOARD_PROVIDER = "DraftKings"
QUOTE_FIELDS = ("spread", "spreadOpen", "homeMoneyline", "awayMoneyline")

# These lines were not available to the model as a ready, forward-looking Week 0
# board. Both games also involved a first-year FBS team with only the newcomer
# fallback prior, so they are retained as results but excluded from every bet output.
# Delaware–Liberty (Week 5): Mark voided the bet for an injury identified before kickoff.
BET_EXCLUDED_GAME_IDS = {401864577, 401866408, 401871050}


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _fetch_cfbd_once(key: str, url: str) -> list[dict]:
    if os.name == "nt":
        config = (f'url = "{url}"\nheader = "Authorization: Bearer {key}"\n'
                  'header = "Accept: application/json"\nsilent\nshow-error\n'
                  'max-time = 45\nwrite-out = "\\n%{http_code}"\n')
        proc = subprocess.run(["curl.exe", "--config", "-"], input=config, text=True,
                              encoding="utf-8", capture_output=True, timeout=55)
        if proc.returncode or "\n" not in proc.stdout:
            raise RuntimeError(f"CFBD line request failed: {proc.stderr.strip()}")
        body, status = proc.stdout.rsplit("\n", 1)
        if not status.startswith("2"):
            raise RuntimeError(f"CFBD line request returned HTTP {status}")
        return json.loads(body)
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {key}", "Accept": "application/json",
        "User-Agent": "cfb-model-v3-market-capture/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def fetch_cfbd(key: str, endpoint: str, params: dict) -> list[dict]:
    """Fetch CFBD data, retrying only transient network and server failures."""
    url = f"{BASE}{endpoint}?{urllib.parse.urlencode(params)}"
    attempts = 3
    for attempt in range(attempts):
        try:
            return _fetch_cfbd_once(key, url)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                subprocess.TimeoutExpired, RuntimeError) as exc:
            status = getattr(exc, "code", None)
            retryable = status is None or 500 <= int(status) < 600
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("CFBD request exhausted retries")


def fetch_lines(key: str) -> list[dict]:
    return fetch_cfbd(key, "/lines", {"year": YEAR, "seasonType": "regular"})


def fetch_games(key: str) -> list[dict]:
    """Fetch the authoritative completed flag and final scores.

    The lines endpoint is intentionally about prices. Its score fields are not a
    reliable completion signal, so final-score publishing uses /games instead.
    """
    return fetch_cfbd(key, "/games", {
        "year": YEAR, "seasonType": "regular", "division": "fbs"})


def fetch_advanced(key: str) -> list[dict]:
    """Regular-season team-game advanced stats, garbage time excluded as in training."""
    return fetch_cfbd(key, "/stats/game/advanced", {
        "year": YEAR, "excludeGarbageTime": "true", "seasonType": "regular"})


def _fetch_public_json(url: str, timeout: int = 45) -> dict:
    """GET a keyless JSON endpoint. Windows goes through curl, as the CFBD fetch does."""
    if os.name == "nt":
        proc = subprocess.run(["curl.exe", "--compressed", "-s", "-S", "-m", str(timeout), url],
                              capture_output=True, timeout=timeout + 10)
        if proc.returncode:
            raise RuntimeError(f"request failed: {proc.stderr.decode(errors='replace').strip()}")
        return json.loads(proc.stdout.decode("utf-8"))
    request = urllib.request.Request(url, headers={
        "Accept": "application/json", "User-Agent": "cfb-model-v3-market-capture/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_espn_lines(now: datetime, schedule_path: Path = SCHEDULE, fetch=None) -> list[dict]:
    """Upcoming DraftKings quotes, mapped by ESPN/CFBD id to our schedule.

    ESPN calls its latest displayed prices ``close`` even before kickoff. We record
    retrieval time only; these are not certified sportsbook closing quotes.
    """
    get = fetch or _fetch_public_json
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    championship_path = ROOT / 'viz/data/championship_weekend.json'
    if schedule_path == SCHEDULE and championship_path.exists():
        known = {int(g['id']) for g in schedule}
        for g in json.loads(championship_path.read_text(encoding='utf-8')).get('games', []):
            if g.get('start') and int(g['id']) not in known:
                schedule.append({'id': int(g['id']), 'h': g['home_team'], 'a': g['away_team'],
                                 'n': g['neutral'], 'w': g['week'], 'd': g['start'][:10],
                                 'f': g.get('result') is not None})
    upcoming = {int(g["id"]): g for g in schedule if g.get("id") and not g.get("f")
                and now.date().isoformat() <= g.get("d", "")
                <= datetime.fromordinal(now.date().toordinal() + 8).date().isoformat()}
    rows = []
    for week in sorted({int(g["w"]) for g in upcoming.values()}):
        query = {"dates": YEAR, "seasontype": 2, "week": week, "groups": 80, "limit": 500}
        payload = get(f"{ESPN_SCOREBOARD}?{urllib.parse.urlencode(query)}")
        if "events" not in payload:
            raise RuntimeError("ESPN odds response has no events")
        for event in payload["events"]:
            game = upcoming.get(int(event["id"]))
            if game is None:
                continue
            comp = (event.get("competitions") or [{}])[0]
            start = event.get("date")
            if not start or parse_time(start) <= now:
                continue
            for odds in comp.get("odds") or []:
                provider = (odds.get("provider") or {}).get("name", "")
                if provider.replace(" ", "").lower() != "draftkings":
                    continue

                def number(market, side, phase, field):
                    value = (((odds.get(market) or {}).get(side) or {}).get(phase) or {}).get(field)
                    try:
                        value = float(value)
                        return value if (math.isfinite(value) and abs(value) < 100000
                                         and (field != "odds" or value != 0)) else None
                    except (TypeError, ValueError):
                        return None
                line = {"provider": "DraftKings", "source": "ESPN scoreboard",
                        "spread": number("pointSpread", "home", "close", "line"),
                        "spreadOpen": number("pointSpread", "home", "open", "line"),
                        "homeMoneyline": number("moneyline", "home", "close", "odds"),
                        "awayMoneyline": number("moneyline", "away", "close", "odds")}
                if all(line[field] is None for field in QUOTE_FIELDS):
                    continue
                rows.append({"id": int(event["id"]), "week": game["w"],
                             "startDate": start, "homeTeam": game["h"],
                             "awayTeam": game["a"], "neutralSite": bool(game.get("n")),
                             "lines": [line]})
                break
    return rows


def merge_line_feeds(cfbd: list[dict] | None, espn: list[dict]) -> list[dict]:
    """Prefer ESPN DraftKings fields; retain CFBD coverage and other books."""
    merged = {int(g["id"]): {**g, "lines": [dict(line) for line in g.get("lines") or []]}
              for g in cfbd or []}
    for game in espn:
        old = merged.get(int(game["id"]), {**game, "lines": []})
        fallback = next((line for line in old["lines"]
                         if PROVIDER_ALIAS.get(line.get("provider"), line.get("provider"))
                         == BOARD_PROVIDER), {})
        preferred = dict(game["lines"][0])
        used_fallback = False
        for field in QUOTE_FIELDS:
            if preferred.get(field) is None:
                preferred[field] = fallback.get(field)
                used_fallback |= fallback.get(field) is not None
        if used_fallback:
            preferred["source"] = "ESPN scoreboard; CFBD /lines fallback"
        others = [line for line in old["lines"]
                  if PROVIDER_ALIAS.get(line.get("provider"), line.get("provider")) != BOARD_PROVIDER]
        merged[int(game["id"])] = {**old, **game, "lines": others + [preferred]}
    return list(merged.values())


def fetch_espn_games(now: datetime, schedule_path: Path = SCHEDULE,
                     fetch=None) -> list[dict]:
    """Final scores from ESPN's public scoreboard, in the shape of CFBD /games.

    Scores must not depend on the CFBD call budget: when that runs out mid-month the
    lines stop, but results still have to reach the schedule so bets are graded and
    ratings replay. CFBD's game ids are ESPN's event ids and ESPN's regular-season
    week numbers are the schedule's, so a game is matched by id alone. Team names,
    week and season type come from our own schedule, so every downstream reader sees
    the same spellings it saw from CFBD. Only weeks that have started (or start
    within eight days, for the PFF freeze) are requested. ``fetch`` replaces the
    network in tests.
    """
    get = fetch or _fetch_public_json
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    horizon = now.date().toordinal() + 8
    weeks = sorted({int(r["w"]) for r in schedule
                    if r.get("w") is not None and r.get("d")
                    and datetime.fromisoformat(r["d"]).date().toordinal() <= horizon})
    by_id = {int(r["id"]): r for r in schedule if r.get("id") is not None}
    out = []
    for week in weeks:
        query = {"dates": YEAR, "seasontype": 2, "week": week, "groups": 80, "limit": 500}
        payload = get(f"{ESPN_SCOREBOARD}?{urllib.parse.urlencode(query)}")
        for event in payload.get("events", []):
            row = by_id.get(int(event["id"]))
            if row is None:
                continue
            comp = (event.get("competitions") or [{}])[0]
            status = (comp.get("status") or event.get("status") or {}).get("type", {})
            sides = {c.get("homeAway"): c for c in comp.get("competitors", [])}
            completed = bool(status.get("completed")) and status.get("name") == "STATUS_FINAL"
            points = {}
            for side in ("home", "away"):
                score = (sides.get(side) or {}).get("score")
                points[side] = int(score) if completed and score not in (None, "") else None
            out.append({"id": int(event["id"]), "week": int(row["w"]),
                        "seasonType": "regular", "startDate": event.get("date"),
                        "homeTeam": row["h"], "awayTeam": row["a"],
                        "completed": completed and None not in points.values(),
                        "homePoints": points["home"], "awayPoints": points["away"]})
    return out


def postseason_week(start: str) -> int:
    """Calendar week a postseason game is played in, continuing the regular count.

    ESPN and CFBD file every bowl and playoff game under one "postseason week 1",
    which put the whole CFP on a single board slate and let its rows collide with
    the last regular week. Weeks run Tuesday to Monday Eastern, like the board's
    own regular weeks, so the first round is week 16, the quarterfinals week 18,
    the semifinals week 20 and the title game week 21.
    """
    eastern = parse_time(start) - timedelta(hours=5)  # EST for the whole postseason
    anchor, week = POSTSEASON_WEEK_ANCHOR
    return week + (eastern.date() - anchor).days // 7


def cfp_round(event: dict) -> str | None:
    comp = (event.get("competitions") or [{}])[0]
    text = " ".join(n.get("headline") or "" for n in comp.get("notes") or []).lower()
    if "college football playoff" not in text:
        return None
    return next((code for phrase, code in CFP_ROUNDS if phrase in text), None)


def fetch_espn_cfp(now: datetime, known_teams: set[str] | None = None,
                   fetch=None) -> list[dict]:
    """Every College Football Playoff game ESPN lists, with scores and DraftKings odds.

    Bowls are left out on purpose: opt-outs make their prices and results poor
    evidence, so only CFP games reach the board, the grading and the ratings.
    ESPN's postseason week 999 is its CFP-only calendar entry. Games whose sides are
    still TBD, or name a team the model does not rate, are skipped.
    """
    get = fetch or _fetch_public_json
    query = {"dates": YEAR, "seasontype": 3, "week": 999, "groups": 80, "limit": 500}
    payload = get(f"{ESPN_SCOREBOARD}?{urllib.parse.urlencode(query)}")
    if "events" not in payload:
        raise RuntimeError("ESPN postseason response has no events")
    out = []
    for event in payload["events"]:
        round_code = cfp_round(event)
        start = event.get("date")
        if round_code is None or not start:
            continue
        comp = (event.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        names = {side: ((sides.get(side) or {}).get("team") or {}).get("location")
                 for side in ("home", "away")}
        if not all(names.values()) or "TBD" in names.values():
            continue
        if known_teams is not None and not set(names.values()) <= known_teams:
            continue
        status = (comp.get("status") or event.get("status") or {}).get("type", {})
        completed = bool(status.get("completed")) and status.get("name") == "STATUS_FINAL"
        points = {}
        for side in ("home", "away"):
            score = (sides.get(side) or {}).get("score")
            points[side] = int(score) if completed and score not in (None, "") else None
        line = None
        for odds in comp.get("odds") or []:
            provider = (odds.get("provider") or {}).get("name", "")
            if provider.replace(" ", "").lower() != "draftkings":
                continue

            def number(market, side, phase, field):
                value = (((odds.get(market) or {}).get(side) or {}).get(phase) or {}).get(field)
                try:
                    value = float(value)
                    return value if (math.isfinite(value) and abs(value) < 100000
                                     and (field != "odds" or value != 0)) else None
                except (TypeError, ValueError):
                    return None
            line = {"provider": "DraftKings", "source": "ESPN scoreboard",
                    "spread": number("pointSpread", "home", "close", "line"),
                    "spreadOpen": number("pointSpread", "home", "open", "line"),
                    "homeMoneyline": number("moneyline", "home", "close", "odds"),
                    "awayMoneyline": number("moneyline", "away", "close", "odds")}
            if all(line[field] is None for field in QUOTE_FIELDS):
                line = None
            break
        out.append({"id": int(event["id"]), "week": postseason_week(start),
                    "seasonType": "postseason", "cfpRound": round_code,
                    "startDate": start, "homeTeam": names["home"],
                    "awayTeam": names["away"], "neutralSite": bool(comp.get("neutralSite")),
                    "completed": completed and None not in points.values(),
                    "homePoints": points["home"], "awayPoints": points["away"],
                    "line": line})
    return out


def cfp_line_rows(cfp: list[dict], now: datetime) -> list[dict]:
    """Upcoming CFP games with a DraftKings price, in the line-feed shape."""
    return [{**{k: g[k] for k in ("id", "week", "seasonType", "cfpRound", "startDate",
                                  "homeTeam", "awayTeam", "neutralSite")},
             "lines": [dict(g["line"])]}
            for g in cfp if g.get("line") and parse_time(g["startDate"]) > now]


def publish_postseason(cfp: list[dict], path: Path = POSTSEASON) -> int:
    """Merge CFP fixtures and finals into viz/data/postseason.json.

    Kept apart from schedule.json on purpose: the playoff simulation, the committee
    archive and Most Deserving read that file as the regular season. A row ESPN
    stops returning is kept, and a final, once written, is never removed.
    """
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows = {int(r["id"]): r for r in old.get("games", [])}
    for g in cfp:
        row = {"id": g["id"], "w": g["week"], "st": "postseason", "r": g["cfpRound"],
               "start": g["startDate"], "d": g["startDate"][:10],
               "h": g["homeTeam"], "a": g["awayTeam"], "n": int(bool(g["neutralSite"]))}
        prior = rows.get(g["id"], {})
        if prior.get("f"):
            row.update({k: prior[k] for k in ("f", "hp", "ap")})
        elif g.get("completed"):
            row.update({"f": 1, "hp": g["homePoints"], "ap": g["awayPoints"]})
        rows[g["id"]] = {**prior, **row}
    games = sorted(rows.values(), key=lambda r: (r["start"], r["id"]))
    payload = {"season": YEAR, "source": "ESPN scoreboard, CFP calendar (seasontype 3, week 999)",
               "week_basis": "calendar week played, Tuesday to Monday Eastern",
               "games": games}
    before = {int(r["id"]): r for r in old.get("games", [])}
    changed = sum(1 for g in games if before.get(int(g["id"])) != g)
    if payload != old:
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return changed


def load_postseason(path: Path = POSTSEASON) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("games", [])


def publish_form(raw: list[dict], form_path: Path = FORM) -> int:
    """Write the committed form table; returns the number of team-game rows."""
    payload = ER.compact_form_payload(raw, YEAR)
    form_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    if not form_path.exists() or form_path.read_text(encoding="utf-8") != text:
        form_path.write_text(text, encoding="utf-8")
    return len(payload["rows"])


def form_missing_finals(games: list[dict], now: datetime,
                        form_path: Path = FORM, window_days: float = 7.0) -> list[int]:
    """Recent completed regular-season games the committed form table lacks.

    CFBD's free tier is a monthly call budget, so the advanced-stats pull runs only
    when a final from the last week is not in the table yet. This allows recovery
    after a midweek API-budget reset. The window keeps a
    game CFBD never processes from triggering a pull on every capture forever.
    """
    payload = ER.load_form_payload(form_path)
    covered = set()
    if payload:
        fields = payload.get("fields", ER.FORM_FIELDS)
        for values in payload.get("rows", []):
            row = dict(zip(fields, values))
            covered.add((row.get("week"), row.get("team"), row.get("opponent")))
    out = []
    for game in games:
        if not game.get("completed") or game.get("seasonType", "regular") != "regular":
            continue
        start = game.get("startDate")
        if payload and start and (now - parse_time(start)).total_seconds() > window_days * 86400:
            continue
        if (game.get("week"), game.get("homeTeam"), game.get("awayTeam")) not in covered:
            out.append(int(game["id"]))
    return out


def _fetch_json(url: str, key: str, timeout: int = 60) -> dict:
    """GET with a bearer key. Windows goes through curl, as the CFBD fetch does."""
    if os.name == "nt":
        config = (f'url = "{url}"\nheader = "Authorization: Bearer {key}"\n'
                  'header = "Accept: application/json"\nsilent\nshow-error\n'
                  f'max-time = {timeout}\nwrite-out = "\\n%{{http_code}}"\n')
        proc = subprocess.run(["curl.exe", "--config", "-"], input=config, text=True,
                              encoding="utf-8", capture_output=True, timeout=timeout + 10)
        if proc.returncode or "\n" not in proc.stdout:
            raise RuntimeError(f"request failed: {proc.stderr.strip()}")
        body, status = proc.stdout.rsplit("\n", 1)
        if not status.startswith("2"):
            raise RuntimeError(f"request returned HTTP {status}")
        return json.loads(body)
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {key}", "Accept": "application/json",
        "User-Agent": "cfb-model-v3-market-capture/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _pff_get(key: str, path: str, params: dict) -> dict:
    return _fetch_json(f"{ER.PFF_BASE}{path}?{urllib.parse.urlencode(params)}", key)


def publish_pff_form(key: str, games: list[dict], now: datetime, teams,
                     path: Path = PFF_FORM, max_requests: int = 12,
                     fetch=None) -> list[int]:
    """Stage PFF's season-to-date table through every week with a completed game.

    A cutoff is re-pulled on every capture until the next week's first kickoff, so
    games PFF charts late still land before that week is predicted, and it is frozen
    after that kickoff: a table never changes once the games it prices have started.
    Returns the cutoffs fetched this run. ``fetch`` replaces the network in tests.
    """
    get = fetch or (lambda p, params: _pff_get(key, p, params))
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists()
               else {"season": YEAR, "cutoffs": {}, "frozen": [], "fetched_at": {}})
    regular = [g for g in games if g.get("seasonType", "regular") == "regular"]
    done = sorted({int(g["week"]) for g in regular if g.get("completed")
                   and g.get("week") is not None})
    starts: dict[int, datetime] = {}
    for g in regular:
        if g.get("week") is not None and g.get("startDate"):
            w, t = int(g["week"]), parse_time(g["startDate"])
            starts[w] = min(starts.get(w, t), t)
    frozen = set(payload.get("frozen", []))
    fetched, requests = [], 0
    for cutoff in done:
        if cutoff in frozen:
            continue
        nxt = starts.get(cutoff + 1)
        if str(cutoff) in payload["cutoffs"] and nxt is not None and now >= nxt:
            frozen.add(cutoff)
            continue
        if requests + 3 > max_requests:
            break
        if "directory" not in payload:
            payload["directory"] = [
                {"franchise_id": r.get("franchiseId", r.get("franchise_id")),
                 "city": r.get("city")}
                for r in get("/v2/ncaa/teams", {"season": YEAR}).get("rows", [])]
            requests += 1
        ids = ",".join(str(w) for w in ER.pff_week_ids(YEAR, cutoff))
        tables = [get("/v2/ncaa/teams/stats",
                      {"season": YEAR, "category": c, "weekIds": ids}).get("rows", [])
                  for c in ER.PFF_CATEGORIES]
        requests += len(tables)
        composite = ER.pff_composite(payload["directory"], *tables, teams)
        if composite:
            payload["cutoffs"][str(cutoff)] = composite
            payload["fetched_at"][str(cutoff)] = iso(now)
            fetched.append(cutoff)
        if nxt is not None and now >= nxt:
            frozen.add(cutoff)
    payload["frozen"] = sorted(frozen)
    payload["source"] = ("PFF /v2/ncaa/teams/stats offense- and defense-overall-success, "
                         "season to date through each CFBD week")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False),
                    encoding="utf-8")
    return fetched


def publish_finals(games: list[dict], schedule_path: Path = SCHEDULE) -> int:
    """Merge completed CFBD scores into the compact schedule used by the site."""
    if not schedule_path.exists():
        return 0
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    by_id = {int(g["id"]): g for g in games if g.get("id") is not None}
    changed = 0
    for row in schedule:
        game = by_id.get(int(row["id"])) if row.get("id") is not None else None
        if not game or not game.get("completed"):
            continue
        hp, ap = game.get("homePoints"), game.get("awayPoints")
        if hp is None or ap is None:
            continue
        final = {"f": 1, "hp": int(hp), "ap": int(ap)}
        if any(row.get(key) != value for key, value in final.items()):
            row.update(final)
            changed += 1
    if changed:
        schedule_path.write_text(json.dumps(schedule), encoding="utf-8")
    return changed


def _sigmoid(value: float) -> float:
    value = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def _static_win_probability(model: dict, home: str, away: str,
                            is_home: float = 0.0) -> float:
    a, b = model["teams"][home], model["teams"][away]
    diff = [x - y for x, y in zip(a, b)]
    logistic, margin = model["logistic"], model["margin"]
    z = (logistic.get("intercept", 0.0)
         + sum(c * x for c, x in zip(logistic["coef"], diff))
         + is_home * logistic["hfa"])
    m = (margin.get("intercept", 0.0)
         + sum(c * x for c, x in zip(margin["coef"], diff))
         + is_home * margin["hfa"])
    p = (model["ens_w"] * _sigmoid(z)
         + (1.0 - model["ens_w"])
         * 0.5 * (1.0 + math.erf(m / margin["sigma"] / math.sqrt(2.0))))
    p = max(1e-8, min(1.0 - 1e-8, p))
    scale = model.get("probability_scale", 1.0)
    return _sigmoid(scale * math.log(p / (1.0 - p)))


def _power_snapshot(model: dict, names: list[str], dynamic_ratings: dict) -> list[dict]:
    """Exact compact-data port of src.dynamic.current_power_ratings."""
    blend = float(model.get("dynamic", {}).get("blend", 0.75))
    mean_dynamic = sum(dynamic_ratings[t] for t in names) / len(names)
    rows = []
    for team in names:
        opponents = [opp for opp in names if opp != team]
        static_power = sum(_static_win_probability(model, team, opp)
                           for opp in opponents) / len(opponents)
        dynamic_power = sum(_sigmoid(dynamic_ratings[team] - dynamic_ratings[opp])
                            for opp in opponents) / len(opponents)
        # The published frame is standardized, so the average opponent is its mean
        # vector. Build a temporary mean row to use the exact frozen model math.
        mean_name = "__rating_field_average__"
        mean_vec = [sum(model["teams"][t][i] for t in names) / len(names)
                    for i in range(len(model["features"]))]
        model["teams"][mean_name] = mean_vec
        static_average = _static_win_probability(model, team, mean_name)
        model["teams"].pop(mean_name, None)
        dynamic_average = _sigmoid(dynamic_ratings[team] - mean_dynamic)
        rows.append({
            "team": team,
            "power": (1.0 - blend) * static_power + blend * dynamic_power,
            "vs_average": ((1.0 - blend) * static_average
                           + blend * dynamic_average),
        })
    rows.sort(key=lambda row: (-row["power"], row["team"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        row["power"] = round(row["power"], 6)
        row["vs_average"] = round(row["vs_average"], 6)
    return rows


def _read_optional_json(path: Path | None, fallback):
    if path is None or not path.exists():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], q: float) -> float | None:
    """Linear percentile matching pandas/numpy's default interpolation."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _schedule_strength(model: dict, names: list[str], schedule: list[dict]) -> dict:
    """Mean standardized opponent strength using the exporter's exact definition."""
    features = model.get("features") or []
    try:
        oi, di = features.index("O"), features.index("D")
    except ValueError:
        return {team: (None, 0) for team in names}
    raw = {team: (float(model["teams"][team][oi])
                  + float(model["teams"][team][di])) / 2.0 for team in names}
    mean = statistics.mean(raw.values())
    sd = statistics.stdev(raw.values()) if len(raw) > 1 else 0.0
    standardized = {team: ((value - mean) / sd if sd else 0.0)
                    for team, value in raw.items()}
    total, count = ({team: 0.0 for team in names}, {team: 0 for team in names})
    field = set(names)
    for game in schedule:
        home, away = game.get("h"), game.get("a")
        home_in, away_in = home in field, away in field
        if home_in and away_in:
            total[home] += standardized[away]; count[home] += 1
            total[away] += standardized[home]; count[away] += 1
        elif home_in or away_in:
            team = home if home_in else away
            total[team] += -2.0; count[team] += 1
    return {team: ((total[team] / count[team]) if count[team] else None,
                   count[team]) for team in names}


def _rating_shell(team: str, model: dict, old_rows: list[dict],
                  team_meta: dict, playoff: dict, schedule_strength: dict) -> dict:
    """Build a complete dashboard row for a model team absent from ratings.json."""
    features = model.get("features") or []
    vector = model["teams"][team]
    values = dict(zip(features, vector))
    po = playoff.get(team, {})
    sos, games = schedule_strength.get(team, (None, 0))
    talent = _percentile([row["talent"] for row in old_rows
                          if row.get("talent") is not None], 0.05)
    row = {
        "team": team,
        "conference": team_meta.get(team, {}).get("conference")
                      or po.get("conference") or "—",
        "O": round(float(values["O"]), 3) if values.get("O") is not None else None,
        "D": round(float(values["D"]), 3) if values.get("D") is not None else None,
        # Newcomers receive the same fifth-percentile frame fallback everywhere.
        # Raw talent is not in the compact model vector, so recover that percentile
        # from the already-published rows until the full exporter next runs.
        "talent": round(float(talent), 3) if talent is not None else None,
        "returning": (round(float(values["returning"]), 3)
                      if values.get("returning") is not None else None),
        "sos": round(float(sos), 3) if sos is not None else None,
        "games": games,
        "avg_wins": po.get("avg_wins"),
        "avg_losses": po.get("avg_losses"),
    }
    for key in ("conf_champ", "playoff", "bye", "sf", "final", "champ"):
        row[key] = po.get(key, 0.0)
    return row


def replay_published_results(schedule_path: Path = SCHEDULE, model_path: Path = MODEL,
                             ratings_path: Path = RATINGS,
                             teams_path: Path | None = TEAMS,
                             playoff_path: Path | None = PLAYOFF,
                             form_path: Path = FORM, pff_path: Path = PFF_FORM,
                             postseason_path: Path | None = POSTSEASON) -> int:
    """Replay every published final from the preseason baseline, grouped by week.

    Rebuilding from the baseline on every capture makes the operation idempotent and
    preserves the validated no-within-week-lookahead rule even while a week is only
    partially complete.
    """
    if not (schedule_path.exists() and model_path.exists() and ratings_path.exists()):
        return 0
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    model = json.loads(model_path.read_text(encoding="utf-8"))
    ratings = json.loads(ratings_path.read_text(encoding="utf-8"))
    if model.get("ensemble"):
        # CFP finals replay after the regular season (slate week + 100), so each
        # round is predicted from ratings that include the rounds before it.
        postseason = load_postseason(postseason_path) if postseason_path else []
        return _replay_ensemble(schedule + postseason, model, ratings, model_path,
                                ratings_path, teams_path, playoff_path, form_path,
                                pff_path, strength_schedule=schedule)
    dynamic = model.get("dynamic") or {}
    current = dynamic.get("ratings") or {}
    # The compact model is the authoritative FBS universe. This deliberately does
    # not inherit the old 136-row ratings truncation: 2026 newcomers have fallback
    # vectors and are fully rated members of the schedule and simulation.
    names = [team for team in model.get("teams", {}) if team in current]
    if len(names) < 2:
        return 0

    baseline = dict(dynamic.get("preseason_ratings") or current)
    state = dict(baseline)
    finals = [g for g in schedule if g.get("f") and g.get("hp") is not None
              and g.get("ap") is not None and g.get("h") in names and g.get("a") in names]
    by_week: dict[int, list[dict]] = {}
    for game in finals:
        by_week.setdefault(int(game.get("w") or 0), []).append(game)

    preseason = _power_snapshot(model, names, state)
    history = [{"week": 0, "label": "Preseason", "completed_games": 0,
                "teams": preseason}]
    completed = 0
    game_history = []
    k = float(dynamic.get("k", 0.20))
    margin_sigma = float(model["margin"]["sigma"])
    for week in sorted(by_week):
        changes: dict[str, float] = {}
        for game in by_week[week]:
            home, away = game["h"], game["a"]
            home_field = 0.0 if game.get("n") else 1.0
            gap = state[home] - state[away] + model["logistic"]["hfa"] * home_field
            expected = _sigmoid(gap)
            margin = float(game["hp"]) - float(game["ap"])
            expected_margin = margin_sigma * statistics.NormalDist().inv_cdf(
                min(max(expected, 0.01), 0.99))
            margin_score = min(max(
                (margin - expected_margin) / margin_sigma, -2.5), 2.5)
            delta = k * margin_score
            # Use this slate's starting state, never today's/postgame ratings.
            pregame_model = {**model, "dynamic": {**dynamic, "ratings": state}}
            game_history.append({
                "id": game.get("id"), "week": week, "date": game.get("d"),
                "home": home, "away": away, "neutral": bool(game.get("n")),
                "home_score": int(game["hp"]), "away_score": int(game["ap"]),
                "p_home": model_probability(pregame_model, home, away, bool(game.get("n"))),
                "home_rating_delta": round(delta, 8),
            })
            changes[home] = changes.get(home, 0.0) + delta
            changes[away] = changes.get(away, 0.0) - delta
        for team, delta in changes.items():
            state[team] += delta
        completed += len(by_week[week])
        unfinished = any(int(g.get("w") or 0) == week and not g.get("f") for g in schedule)
        history.append({"week": week,
                        "label": f"Week {week}{' to date' if unfinished else ''}",
                        "completed_games": completed,
                        "teams": _power_snapshot(model, names, state)})

    current_rows = history[-1]["teams"]
    by_team = {row["team"]: row for row in current_rows}
    old_rows = ratings.get("teams", [])
    old_by_team = {row["team"]: row for row in old_rows}
    team_meta = _read_optional_json(teams_path, {})
    playoff_rows = _read_optional_json(playoff_path, {}).get("teams", [])
    playoff = {row["team"]: row for row in playoff_rows}
    strengths = _schedule_strength(model, names, schedule)
    updated_rows = []
    for team in names:
        old = old_by_team.get(team) or _rating_shell(
            team, model, old_rows, team_meta, playoff, strengths)
        new = by_team[team]
        updated_rows.append({**old, "rank": new["rank"], "power": new["power"],
                             "vs_average": new["vs_average"]})
    updated_rows.sort(key=lambda row: (row.get("rank", 999), row["team"]))
    ratings["teams"] = updated_rows
    ratings["history"] = history
    ratings["game_history"] = game_history
    ratings["game_history_basis"] = "Replayed start-of-week model; natural-logit rating changes"
    ratings["updated_through"] = {
        "completed_fbs_games": len(finals),
        "week": max(by_week) if by_week else 0,
    }
    dynamic["preseason_ratings"] = baseline
    dynamic["ratings"] = {**current, **state}
    dynamic["k"] = k
    dynamic["update_rule"] = "robust_margin_residual_v1"
    dynamic["margin_score_cap"] = 2.5
    dynamic["completed_games"] = len(finals)
    dynamic["updated_through_week"] = max(by_week) if by_week else 0
    model["dynamic"] = dynamic
    model_path.write_text(json.dumps(model, indent=1, allow_nan=False), encoding="utf-8")
    ratings_path.write_text(json.dumps(ratings, indent=1, allow_nan=False), encoding="utf-8")
    return len(finals)


def _ensemble_finals(schedule: list[dict], names: set[str]) -> list[dict]:
    return [{"id": g.get("id"), "week": int(g.get("w") or 0),
             "season_type": g.get("st", "regular"), "date": g.get("d"),
             "home": g["h"], "away": g["a"], "neutral": bool(g.get("n")),
             "home_score": int(g["hp"]), "away_score": int(g["ap"])}
            for g in schedule
            if g.get("f") and g.get("hp") is not None and g.get("ap") is not None
            and g.get("h") in names and g.get("a") in names]


def _merge_rating_rows(ratings: dict, model: dict, names: list[str], current_rows,
                       schedule, teams_path, playoff_path) -> list[dict]:
    by_team = {row["team"]: row for row in current_rows}
    old_rows = ratings.get("teams", [])
    old_by_team = {row["team"]: row for row in old_rows}
    team_meta = _read_optional_json(teams_path, {})
    playoff_rows = _read_optional_json(playoff_path, {}).get("teams", [])
    playoff = {row["team"]: row for row in playoff_rows}
    strengths = _schedule_strength(model, names, schedule)
    updated_rows = []
    for team in names:
        old = old_by_team.get(team) or _rating_shell(
            team, model, old_rows, team_meta, playoff, strengths)
        new = by_team[team]
        updated_rows.append({**old, "rank": new["rank"], "power": new["power"],
                             "vs_average": new["vs_average"]})
    updated_rows.sort(key=lambda row: (row.get("rank", 999), row["team"]))
    return updated_rows


def _replay_ensemble(schedule, model, ratings, model_path, ratings_path,
                     teams_path, playoff_path, form_path, pff_path=None,
                     strength_schedule=None) -> int:
    """v5: replay every published final into all ensemble members from week 0.

    Like the v4 path this rebuilds from the preseason baseline on every capture, so
    it is idempotent and never lets a same-week result reach a same-week prediction.
    """
    ensemble = model["ensemble"]
    names = [team for team in model.get("teams", {})
             if team in ensemble["members"][0]["initial"]]
    if len(names) < 2:
        return 0
    finals = _ensemble_finals(schedule, set(names))
    rows = ER.form_rows(ER.load_form_payload(form_path), names)
    pff = ER.load_form_payload(pff_path) if pff_path is not None else None
    war = ER.load_form_payload(WAR_TEAM)
    result = ER.replay(ensemble, finals, rows, pff=pff, war=war)

    # The preseason row is drawn with the stack week 1 was actually predicted with:
    # week 1 reads an empty PFF table ({} -> PFF stack, zeros) and, with the WAR
    # payload present, an empty WAR table ({} -> WAR stack). initial_state alone
    # leaves both None, the base stack, whose heavier prior_level weight put every
    # strong team 1-2pp higher at week 0 than any later week could be compared with,
    # so "since preseason" read a stack switch as a decline (Ole Miss -1.7pp that was
    # +0.1pp like for like).
    preseason = ER.initial_state(ensemble)
    preseason["pff"] = ER.pff_table(pff, 1)
    preseason["war"] = ER.war_table(war, 1)
    preseason["slate"] = 1
    history = [{"week": 0, "label": "Preseason", "completed_games": 0,
                "teams": ER.power_table(ensemble, preseason, names)}]
    completed = 0
    for key, snapshot in result["snapshots"]:
        slate = [e for e in result["events"] if e["slate"] == key]
        completed += len(slate)
        week = slate[0]["week"]
        postseason = slate[0]["season_type"] == "postseason"
        unfinished = any(int(g.get("w") or 0) == week and not g.get("f")
                         and (g.get("st") == "postseason") == postseason
                         for g in schedule)
        label = ("Postseason week " if postseason else "Week ") + str(week)
        history.append({"week": key, "label": label + (" to date" if unfinished else ""),
                        "completed_games": completed,
                        "teams": ER.power_table(ensemble, snapshot, names)})
    # Fresh PFF charting can revise the inputs for a week already in progress.
    # Keep published pregame probabilities for completed games while rebuilding
    # the current rating state. Match participants as well as ID to avoid reusing
    # a stale probability for a corrected schedule entry.
    published = {(str(g.get("id")), g.get("home"), g.get("away")): g["p_home"]
                 for g in ratings.get("game_history", [])
                 if g.get("id") is not None and isinstance(g.get("p_home"), (int, float))
                 and 0 <= g["p_home"] <= 1}
    game_history = [{
        "id": e.get("id"), "week": e["week"], "season_type": e["season_type"],
        "date": e.get("date"), "home": e["home"], "away": e["away"],
        "neutral": e["neutral"], "home_score": e["home_score"],
        "away_score": e["away_score"],
        "p_home": published.get((str(e.get("id")), e["home"], e["away"]), e["p_home"]),
        "home_rating_delta": round(e["home_rating_delta"], 8)}
        for e in result["events"]]

    ratings["teams"] = _merge_rating_rows(
        ratings, model, names, history[-1]["teams"],
        schedule if strength_schedule is None else strength_schedule,
        teams_path, playoff_path)
    ratings["history"] = history
    ratings["game_history"] = game_history
    ratings["game_history_basis"] = (
        "Replayed start-of-week v5 ensemble; mean member rating change in logit units")
    ratings["updated_through"] = {
        "completed_fbs_games": len(finals),
        "week": max((e["week"] for e in result["events"]
                     if e["season_type"] != "postseason"), default=0),
    }
    ensemble["state"] = {
        **ER.compact_state(result["state"]),
        "completed_games": len(finals),
        "form_rows": len(rows),
        "updated_through_slate": max((e["slate"] for e in result["events"]), default=0),
        "pff_cutoffs": sorted(int(k) for k in ((pff or {}).get("cutoffs") or {})),
        "war_cutoffs": sorted(int(k) for k in ((war or {}).get("cutoffs") or {})),
    }
    model["ensemble"] = ensemble
    model_path.write_text(json.dumps(model, indent=1, allow_nan=False), encoding="utf-8")
    ratings_path.write_text(json.dumps(ratings, indent=1, allow_nan=False), encoding="utf-8")
    return len(finals)


def confirmed_venues(schedule_path: Path = SCHEDULE, championship_path: Path | None = None) -> dict:
    """Venue metadata belongs to fixtures, never to a sportsbook quote."""
    championship_path = championship_path or ROOT / 'viz/data/championship_weekend.json'
    out = {}
    if schedule_path.exists():
        for g in json.loads(schedule_path.read_text(encoding='utf-8')):
            out[int(g['id'])] = (g['h'], g['a'], bool(g.get('n')))
    if championship_path.exists():
        for g in json.loads(championship_path.read_text(encoding='utf-8')).get('games', []):
            out[int(g['id'])] = (g['home_team'], g['away_team'], bool(g['neutral']))
    return out


def fixture_neutral(venues: dict, game_id, home, away, fallback=False) -> bool:
    fixture = venues.get(int(game_id))
    if fixture and (home, away) == fixture[:2]:
        return fixture[2]
    return bool(fallback)


def flatten(raw: list[dict], captured_at: str) -> list[dict]:
    # CFBD can return both an old and new spelling for the same provider/game.
    # Collapse those aliases before downstream identity and hashing logic sees them.
    # Prefer the most complete quote, then the canonical provider spelling, then a
    # deterministic serialized value when two equally complete rows disagree.
    rows: dict[tuple[int, str], tuple[tuple, dict]] = {}
    venues = confirmed_venues()
    for game in raw:
        for line in game.get("lines") or []:
            raw_provider = line.get("provider")
            provider = PROVIDER_ALIAS.get(raw_provider, raw_provider)
            if not provider:
                continue
            row = {"captured_at": captured_at, "season": YEAR,
                   "game_id": int(game["id"]), "week": game.get("week"),
                   "start": game.get("startDate"), "home": game.get("homeTeam"),
                   "away": game.get("awayTeam"), "neutral": fixture_neutral(
                       venues, game['id'], game.get('homeTeam'), game.get('awayTeam'), game.get('neutralSite')),
                   "provider": provider, "source": line.get("source", "CFBD /lines")}
            for field in ("seasonType", "cfpRound"):
                if game.get(field):
                    row[field] = game[field]
            values = {field: line.get(field) for field in QUOTE_FIELDS}
            # CFBD/Bovada uses -100000 as an unavailable-moneyline sentinel on some
            # large favorites and underdogs. It is not a tradable price and, if read
            # literally, makes both sides look 99.9% likely after de-vigging.
            for field in ("homeMoneyline", "awayMoneyline"):
                value = values[field]
                if value is not None and (float(value) == 0 or abs(float(value)) >= 100000):
                    values[field] = None
            if all(values[field] is None for field in QUOTE_FIELDS):
                continue
            row.update(values)
            priority = (
                sum(value is not None for value in values.values()),
                raw_provider == provider,
                json.dumps(values, sort_keys=True, separators=(",", ":"), default=str),
            )
            key = quote_key(row)
            if key not in rows or priority > rows[key][0]:
                rows[key] = (priority, row)
    return [rows[key][1] for key in sorted(rows)]


def quote_key(row: dict) -> tuple:
    return int(row["game_id"]), row["provider"]


def quote_value(row: dict) -> tuple:
    return tuple(row.get(field) for field in QUOTE_FIELDS)


def quote_payload_hash(rows: list[dict]) -> str:
    """Hash quote identities without comparing nullable numeric values."""
    serialized = [json.dumps((quote_key(row), quote_value(row)),
                             separators=(",", ":"), default=str)
                  for row in rows]
    return hashlib.sha256("\n".join(sorted(serialized)).encode()).hexdigest()


def latest_quotes(events: list[dict], before: datetime | None = None,
                  include_removed=False) -> dict[tuple, dict]:
    latest = {}
    for row in events:
        if before is not None and parse_time(row["captured_at"]) > before:
            continue
        latest[quote_key(row)] = row
    return latest if include_removed else {k: v for k, v in latest.items()
                                           if not v.get("removed")}


def implied(odds: float) -> float:
    return 100.0 / (odds + 100.0) if odds > 0 else -odds / (-odds + 100.0)


def moneyline_research_candidate(model_side: float, market_side: float,
                                 minimum_gap: float = .20) -> bool:
    return model_side > .50 and model_side - market_side >= minimum_gap


def no_vig_home(line: dict) -> float | None:
    h, a = line.get("homeMoneyline"), line.get("awayMoneyline")
    if h is None or a is None:
        return None
    ih, ia = implied(float(h)), implied(float(a))
    return ih / (ih + ia)


def sigmoid(value: float) -> float:
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def model_probability(model: dict, home: str, away: str, neutral=False) -> float | None:
    ensemble = model.get("ensemble")
    if ensemble and ensemble.get("state"):
        return ER.probability(ensemble, ensemble["state"], home, away,
                              0.0 if neutral else 1.0)
    a, b = model.get("teams", {}).get(home), model.get("teams", {}).get(away)
    if a is None or b is None:
        return None
    x = [u - v for u, v in zip(a, b)]
    home_flag = 0.0 if neutral else 1.0
    logistic, margin = model["logistic"], model["margin"]
    z = logistic.get("intercept", 0.0) + sum(c*v for c, v in zip(logistic["coef"], x)) \
        + home_flag * logistic["hfa"]
    m = margin.get("intercept", 0.0) + sum(c*v for c, v in zip(margin["coef"], x)) \
        + home_flag * margin["hfa"]
    p = model["ens_w"] * sigmoid(z) + (1-model["ens_w"]) * .5 * (
        1 + math.erf((m / margin["sigma"]) / math.sqrt(2)))
    p = max(1e-8, min(1-1e-8, p))
    p = sigmoid(model.get("probability_scale", 1.0) * math.log(p / (1-p)))
    dynamic = model.get("dynamic") or {}
    ratings = dynamic.get("ratings") or {}
    if home in ratings and away in ratings:
        pdyn = sigmoid(ratings[home] - ratings[away] + home_flag * logistic["hfa"])
        p = (1-dynamic.get("blend", 0.0))*p + dynamic.get("blend", 0.0)*pdyn
    return p


def _static_margin(model: dict, home: str, away: str, neutral=False) -> float | None:
    """Pregame margin from the season-fixed team frame (the Week 1 basis)."""
    a, b = model.get("teams", {}).get(home), model.get("teams", {}).get(away)
    if a is None or b is None:
        return None
    margin = model["margin"]
    return (float(margin.get("intercept", 0.0))
            + sum(float(c) * (float(x) - float(y))
                  for c, x, y in zip(margin["coef"], a, b))
            + (0.0 if neutral else 1.0) * float(margin["hfa"]))


def _margin_from_probability(model: dict, probability: float) -> float:
    """Mirror the Market Board's probability-to-margin link."""
    clipped = min(max(float(probability), .001), .999)
    ensemble = model.get("ensemble")
    sigma = (ensemble["margin_sigma"] if ensemble and ensemble.get("state")
             else model["margin"]["sigma"])
    return float(sigma) * statistics.NormalDist().inv_cdf(clipped)


def _rating_snapshot_for_week(ratings: dict, week: int | None) -> dict[str, dict]:
    """Return the latest rating table that existed before ``week`` began."""
    candidates = [row for row in ratings.get("history", [])
                  if int(row.get("week") or 0) < int(week or 0)]
    source = max(candidates, key=lambda row: int(row.get("week") or 0), default=None)
    rows = source.get("teams", []) if source else ratings.get("teams", [])
    return {row["team"]: row for row in rows}


def _model_at_start_of_week(model: dict, ratings: dict, week: int,
                            season_type: str = "regular",
                            form_path: Path = FORM, pff_path: Path = PFF_FORM) -> dict:
    """Rebuild the raw dynamic state using results strictly before ``week``.

    This matters during a partially completed slate: the published current state may
    already contain Saturday finals, but a Sunday game from the same week must still
    use the common start-of-week ratings.
    """
    ensemble = model.get("ensemble")
    if ensemble and ensemble.get("state"):
        names = list(ensemble["members"][0]["initial"])
        finals = [{"week": int(e.get("week") or 0),
                   "season_type": e.get("season_type", "regular"),
                   "home": e["home"], "away": e["away"],
                   "neutral": bool(e.get("neutral")),
                   "home_score": e["home_score"], "away_score": e["away_score"]}
                  for e in ratings.get("game_history", [])
                  if e.get("home_score") is not None and e.get("away_score") is not None]
        rows = ER.form_rows(ER.load_form_payload(form_path), names)
        state = ER.replay(ensemble, finals, rows,
                          stop_before=ER.slate_key(week, season_type),
                          pff=ER.load_form_payload(pff_path),
                          war=ER.load_form_payload(WAR_TEAM))["state"]
        return {**model, "ensemble": {**ensemble, "state": state}}
    dynamic = model.get("dynamic") or {}
    state = dict(dynamic.get("preseason_ratings") or dynamic.get("ratings") or {})
    for event in ratings.get("game_history", []):
        if int(event.get("week") or 0) >= week:
            continue
        home, away = event.get("home"), event.get("away")
        delta = event.get("home_rating_delta")
        if home not in state or away not in state or delta is None:
            continue
        state[home] += float(delta)
        state[away] -= float(delta)
    return {**model, "dynamic": {**dynamic, "ratings": state}}


def _game_id(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _snapshot_fingerprint(model: dict) -> str:
    payload = json.dumps(model, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def freeze_weekly_model_snapshots(odds: dict, model: dict, ratings: dict,
                                  captured_at: str, form_path: Path = FORM,
                                  pff_path: Path = PFF_FORM) -> int:
    """Attach one immutable, point-in-time rating prediction to every board game.

    A completed game's exact start-of-week probability is recoverable from
    ``ratings.game_history``. Upcoming games use the current published state. Once a
    row has a snapshot this function never rewrites it; a later scheduled board lock
    may replace only games that have not kicked off yet.
    """
    history = {_game_id(row["id"]): row for row in ratings.get("game_history", [])
               if _game_id(row.get("id")) is not None}
    current_power = {row["team"]: row for row in ratings.get("teams", [])}
    fingerprint = _snapshot_fingerprint(model)
    added = 0
    for game in odds.get("weekly", []):
        if game.get("modelSnapshot"):
            continue
        home, away = game.get("home"), game.get("away")
        if home not in model.get("teams", {}) or away not in model.get("teams", {}):
            continue
        week = int(game.get("week") or 0)
        season_type = game.get("seasonType") or "regular"
        slate = ER.slate_key(week, season_type)
        game_id = _game_id(game.get("id"))
        if game_id is None:
            # A hand-entered row with a text id once stopped every capture. Skip it
            # rather than crash; the board shows it without a model number.
            print(f"::warning::Board row {game.get('id')!r} has no numeric game id; no snapshot.")
            continue
        event = history.get(game_id)
        if event is not None:
            probability = float(event["p_home"])
            power = _rating_snapshot_for_week(ratings, slate)
            basis = "replayed start-of-week ratings"
        else:
            pregame_model = _model_at_start_of_week(model, ratings, week, season_type,
                                                    form_path=form_path,
                                                    pff_path=pff_path)
            probability = model_probability(
                pregame_model, home, away, bool(game.get("neutral")))
            power = _rating_snapshot_for_week(ratings, slate) or current_power
            basis = "latest eligible start-of-week ratings"
        if probability is None:
            continue
        # Week 1 was graded on the original season-fixed margin. Week 2 onward uses
        # the margin implied by the same frozen probability shown by the board.
        margin = (_static_margin(model, home, away, bool(game.get("neutral")))
                  if week < 2 else _margin_from_probability(model, probability))
        if margin is None:
            continue
        h_power, a_power = power.get(home, {}), power.get(away, {})
        game["modelSnapshot"] = {
            "lockedAt": min(captured_at, game.get("start") or captured_at),
            "recordedAt": captured_at,
            "basis": basis,
            "modelFingerprint": fingerprint,
            "homeWinProbability": round(probability, 12),
            "homeMargin": round(float(margin), 8),
            "homePower": h_power.get("power"),
            "awayPower": a_power.get("power"),
        }
        added += 1
    return added


def model_fingerprint() -> str:
    return hashlib.sha256(MODEL.read_bytes()).hexdigest()[:16]


def reliability_bucket(edge: float, underdog: bool, historical: dict) -> dict | None:
    label = "underdog" if underdog else "favorite"
    for row in historical.get("calibration_buckets", []):
        if row["side_type"] == label and row["edge_low"] <= edge < row["edge_high"]:
            return row
    return None


def group_games(quotes: dict[tuple, dict]) -> dict[int, list[dict]]:
    games: dict[int, list[dict]] = {}
    for row in quotes.values():
        games.setdefault(int(row["game_id"]), []).append(row)
    return games


def weekly_payload(quotes: dict[tuple, dict]) -> list[dict]:
    out = []
    venues = confirmed_venues()
    for _, lines in group_games(quotes).items():
        # Raw observations from other providers remain in the append-only research
        # ledger, but the public board and the results graded from it are DraftKings
        # only. Mixing books here would make the posted bet impossible to reproduce.
        lines = [row for row in lines if row.get("provider") == BOARD_PROVIDER]
        if not lines:
            continue
        first = lines[0]
        books = {row["provider"]: {**{field: row.get(field) for field in QUOTE_FIELDS},
                                  "source": row.get("source", "CFBD /lines"),
                                  "retrieved_at": row.get("captured_at")}
                 for row in lines}
        row = {"id": first["game_id"], "week": first.get("week"),
               "start": first.get("start"), "home": first.get("home"),
               "away": first.get("away"), "neutral": fixture_neutral(
                   venues, first['game_id'], first.get('home'), first.get('away'), first.get('neutral')),
               "books": books}
        for field in ("seasonType", "cfpRound"):
            if first.get(field):
                row[field] = first[field]
        if int(first["game_id"]) in BET_EXCLUDED_GAME_IDS:
            row["bettingExcluded"] = True
        out.append(row)
    return sorted(out, key=lambda r: (r.get("week") or 99, r.get("start") or ""))


def update_weekly_board(odds: dict, quotes: dict[tuple, dict], captured_at: str,
                        lock_weekly_board: bool) -> bool:
    """Replace the actionable board only at its weekly lock.

    Raw quote observations continue to accumulate between locks. Keeping this write
    separate prevents the public picks and the lines used to grade them from drifting
    as sportsbooks move during the week.
    """
    if not lock_weekly_board and "weekly" in odds:
        existing_source = (odds.get("sources") or {}).get("cfbd_lines") or {}
        odds.setdefault("weekly_lock", {
            "locked_at": existing_source.get("as_of"),
            "cadence": "Monday 12:30 PM ET",
            "timezone": "America/New_York",
            "reason": "pre-lock baseline",
        })
        return False
    replacement = weekly_payload(quotes)
    # A later Monday lock may refresh games that have not started, but it must never
    # rewrite a line or model snapshot after kickoff. Preserve started rows even when
    # the provider stops returning them in its current payload.
    cutoff = parse_time(captured_at)
    existing = {_game_id(row["id"]): row for row in odds.get("weekly", [])
                if _game_id(row.get("id")) is not None}
    incoming = {int(row["id"]): row for row in replacement
                if row.get("id") is not None}
    for game_id, row in existing.items():
        start = row.get("start")
        if start and parse_time(start) <= cutoff:
            incoming[game_id] = row
    odds["weekly"] = sorted(incoming.values(), key=lambda row: (
        row.get("week") or 99, row.get("start") or ""))
    odds["weekly_lock"] = {
        "locked_at": captured_at,
        "cadence": "Monday 12:30 PM ET",
        "timezone": "America/New_York",
        "reason": "scheduled" if lock_weekly_board else "initial bootstrap",
    }
    odds.setdefault("sources", {})["cfbd_lines"] = {
        "book": BOARD_PROVIDER, "as_of": captured_at, "url": BASE + "/",
        "timestamp_semantics": "weekly board lock; Monday 12:30 PM ET"}
    return True


def valid_close(events: list[dict], checks: list[dict], game_id: int,
                kickoff: datetime) -> tuple[list[dict], dict | None]:
    eligible = [c for c in checks if parse_time(c["checked_at"]) <= kickoff]
    if not eligible:
        return [], None
    check = max(eligible, key=lambda c: c["checked_at"])
    age = (kickoff - parse_time(check["checked_at"])).total_seconds() / 3600
    if age > 6:
        return [], {"checked_at": check["checked_at"], "age_hours": age, "qualified": False}
    quotes = latest_quotes(events, parse_time(check["checked_at"]))
    rows = [r for (gid, _), r in quotes.items() if gid == game_id and no_vig_home(r) is not None]
    return rows, {"checked_at": check["checked_at"], "age_hours": age,
                  "qualified": len(rows) >= 2}


def availability_summary() -> dict:
    if not AVAILABILITY.exists():
        return {"events": 0, "last_event_at": None}
    with AVAILABILITY.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {"events": len(rows),
            "last_event_at": max((r.get("observed_at") or "" for r in rows), default=None)}


def display_candidates(rows: list[dict], now: datetime) -> list[dict]:
    """Keep locked candidates until kickoff, independent of later quote checks."""
    return [row for row in rows if row.get("start") and parse_time(row["start"]) > now]


def run(raw: list[dict] | None, now: datetime, games: list[dict] | None = None,
        lock_weekly_board: bool = False, line_source: str = "CFBD /lines") -> dict:
    """One capture. ``raw`` is None when the line fetch failed this time: nothing is
    appended to the quote ledger or the check log (a failed check is not evidence a
    book pulled its price), the board cannot lock, and only results are processed."""
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    captured_at = iso(now)
    lines_checked = raw is not None
    lock_weekly_board = lock_weekly_board and lines_checked
    current = flatten(raw, captured_at) if lines_checked else []
    prior_events = read_jsonl(QUOTES)
    prior = latest_quotes(prior_events, include_removed=True)
    changed = [row for row in current
               if quote_key(row) not in prior or prior[quote_key(row)].get("removed")
               or quote_value(row) != quote_value(prior[quote_key(row)])]
    current_keys = {quote_key(row) for row in current}
    for key, old in prior.items():
        if not lines_checked or key in current_keys or old.get("removed"):
            continue
        tombstone = dict(old)
        tombstone.update({field: None for field in QUOTE_FIELDS})
        tombstone.update({"captured_at": captured_at, "removed": True})
        changed.append(tombstone)
    append_jsonl(QUOTES, changed)
    events = prior_events + changed
    payload_hash = quote_payload_hash(current)
    check = {"checked_at": captured_at, "source": line_source,
             "timestamp_semantics": "retrieval time, not sportsbook quote time",
             "games": len({r["game_id"] for r in current}), "quotes": len(current),
             "changed_quotes": len(changed), "payload_hash": payload_hash}
    if lines_checked:
        append_jsonl(CHECKS, [check])
    checks = read_jsonl(CHECKS)

    # Results are part of the information set for future games, so replay them before
    # creating this capture's candidates or frozen board snapshots. Candidate games
    # below are required to have a kickoff after ``now``; completed rows already own
    # an immutable snapshot and cannot be regraded by this update.
    finals_published = publish_finals(games) if games is not None else 0
    ratings_replayed = replay_published_results()
    model = json.loads(MODEL.read_text())
    historical = json.loads(HISTORICAL.read_text()) if HISTORICAL.exists() else {}
    current_quotes = {quote_key(r): r for r in current}
    existing_entries = read_jsonl(ENTRIES)
    entered = {(int(e["game_id"]), e["side"]) for e in existing_entries}
    candidates, new_entries = [], []
    for game_id, lines in group_games(current_quotes).items():
        if game_id in BET_EXCLUDED_GAME_IDS:
            continue
        ml = [r for r in lines if no_vig_home(r) is not None]
        # One book is a quote, not a consensus. The researched rule was explicitly
        # multi-book and is not allowed to trigger until at least two providers carry
        # valid prices on both sides.
        if len(ml) < 2:
            continue
        first = ml[0]
        start = parse_time(first["start"])
        if start <= now:
            continue
        market_home = statistics.median(no_vig_home(r) for r in ml)
        model_home = model_probability(model, first["home"], first["away"], first.get("neutral"))
        if model_home is None:
            continue
        gap = model_home - market_home
        side = "home" if gap >= 0 else "away"
        team = first["home"] if side == "home" else first["away"]
        market_side = market_home if side == "home" else 1-market_home
        model_side = model_home if side == "home" else 1-model_home
        # A price disagreement is not an outright moneyline pick when the model
        # still makes that selected team more likely to lose than win.
        if not moneyline_research_candidate(model_side, market_side):
            continue
        price = max(float(r[f"{side}Moneyline"]) for r in ml)
        breakeven = implied(price)
        bucket = reliability_bucket(model_side-market_side, price > 0, historical)
        lower = bucket.get("posterior_lower_80") if bucket else None
        cleared = bool(len(ml) >= 2 and lower is not None and lower > breakeven + .01)
        row = {"game_id": game_id, "week": first.get("week"), "start": first["start"],
               "home": first["home"], "away": first["away"], "side": side, "team": team,
               "model_side_p": model_side, "consensus_side_p": market_side,
               "gap": model_side-market_side, "best_price": price,
               "break_even_p": breakeven, "books": len(ml),
               "historical_lower_80": lower, "uncertainty_cleared": cleared,
               "gate": "80% Jeffreys lower bound > best-price break-even + 1pp",
               "model_fingerprint": model_fingerprint()}
        candidates.append(row)
        if lock_weekly_board and (game_id, side) not in entered:
            entry = {"entered_at": captured_at, **row}
            new_entries.append(entry)
            entered.add((game_id, side))
    append_jsonl(ENTRIES, new_entries)
    all_entries = [entry for entry in existing_entries + new_entries
                   if int(entry["game_id"]) not in BET_EXCLUDED_GAME_IDS]

    existing_settlements = {(int(s["game_id"]), s["side"])
                            for s in read_jsonl(SETTLEMENTS)}
    result_rows = games if games is not None else (raw or [])
    raw_by_id = {int(g["id"]): g for g in result_rows}
    new_settlements = []
    for entry in all_entries:
        key = (int(entry["game_id"]), entry["side"])
        game = raw_by_id.get(key[0], {})
        hp = game.get("homePoints", game.get("homeScore"))
        ap = game.get("awayPoints", game.get("awayScore"))
        completed = game.get("completed")
        if (key in existing_settlements or hp is None or ap is None
                or completed is False):
            continue
        close_lines, close_meta = valid_close(events, checks, key[0], parse_time(entry["start"]))
        close_home = (statistics.median(no_vig_home(r) for r in close_lines)
                      if close_lines and close_meta and close_meta["qualified"] else None)
        close_side = (close_home if entry["side"] == "home" else 1-close_home) \
            if close_home is not None else None
        won = hp > ap if entry["side"] == "home" else ap > hp
        new_settlements.append({"settled_at": captured_at, "game_id": key[0],
            "side": key[1], "team": entry["team"], "home_score": hp, "away_score": ap,
            "won": won, "entry_price": entry["best_price"],
            "entry_consensus_p": entry["consensus_side_p"], "close_consensus_p": close_side,
            "consensus_clv": (close_side-entry["consensus_side_p"]
                              if close_side is not None else None),
            "close_capture": close_meta})
    append_jsonl(SETTLEMENTS, new_settlements)
    settlements = read_jsonl(SETTLEMENTS)
    qualified_clv = [s["consensus_clv"] for s in settlements if s.get("consensus_clv") is not None]

    odds = json.loads(ODDS.read_text()) if ODDS.exists() else {"markets": {}, "sources": {}}
    board_updated = update_weekly_board(
        odds, current_quotes, captured_at, lock_weekly_board)
    if board_updated:
        odds["sources"]["cfbd_lines"].update({
            "source": line_source,
            "url": ESPN_SCOREBOARD if line_source.startswith("ESPN") else BASE + "/"})
    published_ratings = (json.loads(RATINGS.read_text())
                         if RATINGS.exists() else {"teams": []})
    frozen_model_snapshots = freeze_weekly_model_snapshots(
        odds, model, published_ratings, captured_at)
    ODDS.write_text(json.dumps(odds, indent=1, allow_nan=False))

    previous_tracking = (json.loads(TRACKING.read_text())
                         if TRACKING.exists() else {})
    candidate_rows = (sorted(candidates, key=lambda r: (-r["gap"], r["start"]))
                      if board_updated
                      else previous_tracking.get("current_candidates", []))
    last_check = checks[-1] if checks else {}
    displayed_candidates = display_candidates(candidate_rows, now)
    tracking = {"checked_at": captured_at, "source": line_source,
        "timestamp_semantics": "retrieval time, not sportsbook quote time",
        "results_source": "ESPN scoreboard" if games is not None else "CFBD /lines",
        "lines_checked_this_check": lines_checked,
        "lines_last_checked_at": last_check.get("checked_at"),
        "quote_events": len(events), "successful_checks": len(checks),
        "changed_quotes_this_check": len(changed),
        "games_with_quotes": (check["games"] if lines_checked
                              else previous_tracking.get("games_with_quotes")),
        "books_with_quotes": (sorted({r["provider"] for r in current}) if lines_checked
                              else previous_tracking.get("books_with_quotes", [])),
        "watchlist_rule": {"minimum_gap": .20, "minimum_books": 2,
            "uncertainty_gate": "80% Jeffreys lower bound > best-price break-even + 1pp",
            "status": "forward research; never an automatic bet"},
        "weekly_board_updated_this_check": board_updated,
        "weekly_board_lock": odds.get("weekly_lock"),
        "frozen_model_snapshots_this_check": frozen_model_snapshots,
        "current_candidates": displayed_candidates,
        "entries": len(all_entries), "new_entries_this_check": len(new_entries),
        "settlements": len(settlements), "qualified_clv_observations": len(qualified_clv),
        "mean_consensus_clv": statistics.mean(qualified_clv) if qualified_clv else None,
        "final_scores_published_this_check": finals_published,
        "completed_rating_games_replayed": ratings_replayed,
        "availability": availability_summary()}
    TRACKING.write_text(json.dumps(tracking, indent=2, allow_nan=False))
    if lines_checked:
        STATUS.write_text(json.dumps(check, indent=2))
    return tracking


def latest_weekly() -> list[dict]:
    events = read_jsonl(QUOTES)
    return weekly_payload(latest_quotes(events)) if events else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing-key", action="store_true")
    parser.add_argument("--lock-weekly-board", action="store_true",
                        help="publish the Monday 12:30 PM ET actionable board")
    args = parser.parse_args()
    load_env()
    key = os.environ.get("CFBD_API_KEY")
    now = utcnow()
    # Scores come from ESPN, so a spent CFBD budget never stops bets being graded.
    # CFBD /games is the fallback only if ESPN itself is down.
    try:
        games = fetch_espn_games(now)
    except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
            RuntimeError, KeyError, ValueError) as exc:
        if not key:
            raise
        print(f"ESPN scoreboard unavailable ({exc}); final scores from CFBD /games.")
        games = fetch_games(key)
    try:
        known = set(json.loads(MODEL.read_text())["teams"])
        cfp = fetch_espn_cfp(now, known)
        changed = publish_postseason(cfp)
        games = list(games or []) + [g for g in cfp]
        print(f"ESPN CFP games: {len(cfp)} ({changed} postseason rows changed).")
    except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
            RuntimeError, KeyError, ValueError) as exc:
        cfp = []
        print(f"ESPN CFP feed unavailable ({exc}); keeping the committed postseason file.")
    lines = None
    if key:
        try:
            lines = fetch_lines(key)
        except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
                RuntimeError) as exc:
            print(f"CFBD lines unavailable ({exc}); trying ESPN odds.")
    else:
        print("CFBD_API_KEY is not configured; using ESPN odds.")
    line_source = "CFBD /lines"
    try:
        espn_lines = fetch_espn_lines(now) + cfp_line_rows(cfp, now)
        if espn_lines:
            lines = merge_line_feeds(lines, espn_lines)
            line_source = "ESPN scoreboard (DraftKings); CFBD /lines fallback" if key else "ESPN scoreboard (DraftKings)"
        print(f"ESPN DraftKings odds: {len(espn_lines)} upcoming games.")
    except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
            RuntimeError, KeyError, ValueError) as exc:
        print(f"ESPN odds unavailable ({exc}); using CFBD lines if available.")
    missing = form_missing_finals(games, now) if key else []
    if missing:
        # Non-fatal: a failed pull replays on the committed table, and the next
        # capture asks again because the finals are still missing from it.
        try:
            rows = publish_form(fetch_advanced(key))
            print(f"Form table refreshed for {len(missing)} missing finals: {rows} rows.")
        except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
                RuntimeError) as exc:
            print(f"Advanced stats unavailable ({exc}); using the committed form table.")
    pff_key = os.environ.get("PFF_API_KEY")
    if pff_key:
        try:
            teams = list(json.loads(MODEL.read_text())["teams"])
            got = publish_pff_form(pff_key, games, now, teams)
            print(f"PFF form cutoffs refreshed: {got or 'none needed'}")
        except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired,
                RuntimeError, KeyError, ValueError) as exc:
            print(f"PFF form unavailable ({exc}); using the committed table.")
    else:
        print("PFF_API_KEY not configured; PFF form not refreshed.")
    tracking = run(lines, now, games, args.lock_weekly_board, line_source)
    print(f"Market check {tracking['checked_at']}: {tracking['games_with_quotes']} games, "
          f"{tracking['changed_quotes_this_check']} changed quotes, "
          f"{len(tracking['current_candidates'])} research candidates, "
          f"{tracking['final_scores_published_this_check']} new final scores, "
          f"{tracking['completed_rating_games_replayed']} rating results replayed.")
    print("Weekly board " + ("locked." if tracking["weekly_board_updated_this_check"]
                             else "unchanged; background capture only."))
    if args.lock_weekly_board and lines is None:
        print("::warning::Weekly board NOT locked: no odds feed was available.")
    print(f"-> {QUOTES}\n-> {TRACKING}")


if __name__ == "__main__":
    main()
