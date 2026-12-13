"""Refresh confirmed title fixtures and final scores; never promote a live lead to final."""
import concurrent.futures
import json
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'viz' / 'data'
ENDPOINT = 'https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard'
P4 = {'SEC': {'Georgia', 'Texas'}, 'ACC': {'Miami', 'Wake Forest'},
      'Big 12': {'Utah', 'Texas Tech'}, 'Big Ten': {'Indiana', 'UCLA'}}


def fetch(query):
    with urllib.request.urlopen(ENDPOINT + '?' + query, timeout=45) as response:
        return json.load(response).get('events', [])


def fixtures(events, meta):
    games, unresolved = [], []
    for event in events:
        competition = event['competitions'][0]
        sides = {x['homeAway']: x for x in competition['competitors']}
        h, a = (sides[x]['team'].get('location', '') for x in ('home', 'away'))
        conf = meta.get(h, {}).get('conference') or meta.get(a, {}).get('conference')
        if h not in meta or a not in meta:
            unresolved.append({'conference': conf, 'home': h, 'away': a, 'id': event['id']})
            continue
        if conf != meta[a]['conference']:
            raise ValueError('Title participants must share a conference')
        if conf in P4 and {h, a} != P4[conf]:
            raise ValueError('Unexpected confirmed P4 matchup: ' + conf)
        status = (competition.get('status') or event['status'])['type']
        result = int(sides['home']['score']) - int(sides['away']['score']) if status.get('completed') and status['name'] == 'STATUS_FINAL' else None
        games.append({'conference': conf, 'home_team': h, 'away_team': a,
                      'neutral': int(competition.get('neutralSite', conf in P4)),
                      'start': event.get('date'),
                      'week': (event.get('week') or {}).get('number', 14),
                      'result': result, 'id': event['id']})
    if any(sum(g['conference'] == c for g in games) != 1 for c in P4):
        raise ValueError('All four confirmed P4 championship fixtures are required')
    if len({t for g in games for t in (g['home_team'], g['away_team'])}) != 2 * len(games):
        raise ValueError('Duplicate championship participant')
    return games, unresolved


def main():
    meta = json.loads((DATA / 'teams.json').read_text())
    events = fetch('dates=20261204&seasontype=2&groups=80&limit=1000') + fetch('dates=20261205&seasontype=2&groups=80&limit=1000')
    games, unresolved = fixtures(events, meta)
    payload = {'season': 2026, 'scope': 'championship-weekend-only', 'simulations': 20000,
               'generated_at': datetime.now(timezone.utc).isoformat(), 'games': games, 'unresolved': unresolved}
    (DATA / 'championship_weekend.json').write_text(json.dumps(payload, indent=2) + '\n')
    schedule = json.loads((DATA / 'schedule.json').read_text())
    pending = {str(g['id']): g for g in schedule if not g.get('f') and g['d'][:10] <= '2026-11-29'}
    queries = [f'dates=20261128&groups={g}&limit=1000' for g in (80, 4, 151)]
    with concurrent.futures.ThreadPoolExecutor() as pool:
        for batch in pool.map(fetch, queries):
            for e in batch:
                if e['id'] not in pending:
                    continue
                c = e['competitions'][0]
                status = (c.get('status') or e['status'])['type']
                if not status.get('completed') or status['name'] != 'STATUS_FINAL':
                    continue
                sides = {x['homeAway']: x for x in c['competitors']}
                pending[e['id']].update(f=1, hp=int(sides['home']['score']), ap=int(sides['away']['score']))
    (DATA / 'schedule.json').write_text(json.dumps(schedule))
    print(f'{len(games)} confirmed title games; {len(unresolved)} awaiting a participant; regular-season games are never simulated')


if __name__ == '__main__':
    main()
