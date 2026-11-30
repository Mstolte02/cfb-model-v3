"""Audit schedule venue flags against ESPN, retaining source evidence and probabilities."""
import concurrent.futures
import json
import subprocess
from pathlib import Path
from scripts import capture_market_snapshot as C

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit' / 'output' / 'venue_audit_2026.json'


def main():
    schedule = json.loads(C.SCHEDULE.read_text())
    weeks = sorted({g['w'] for g in schedule} | {14})
    def fetch(week):
        url = f'{C.ESPN_SCOREBOARD}?dates=2026&seasontype=2&week={week}&groups=80&limit=500'
        return C._fetch_public_json(url).get('events', [])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        events = [e for batch in pool.map(fetch, weeks) for e in batch]
    by_id = {str(e['id']): e for e in events}
    checked, changes, missing = [], [], []
    model = json.loads(C.MODEL.read_text())
    for row in schedule:
        event = by_id.get(str(row['id']))
        if event is None:
            missing.append(row['id'])
            continue
        comp = event['competitions'][0]
        if not isinstance(comp.get('neutralSite'), bool):
            raise ValueError(f'No explicit venue flag: {row["id"]}')
        new = int(comp['neutralSite'])
        evidence = {'id': row['id'], 'home': row['h'], 'away': row['a'],
                    'date': row['d'], 'completed': bool(row.get('f')),
                    'old_neutral': int(bool(row.get('n'))), 'source_neutral': new,
                    'venue': comp.get('venue'), 'source_url': f'https://www.espn.com/college-football/game/_/gameId/{row["id"]}'}
        checked.append(evidence)
        if new != bool(row.get('n')):
            evidence['old_probability_current_state'] = C.model_probability(model, row['h'], row['a'], bool(row.get('n')))
            evidence['corrected_probability_current_state'] = C.model_probability(model, row['h'], row['a'], bool(new))
            changes.append(evidence)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'checked_at': C.iso(C.utcnow()), 'schedule_games': len(schedule),
        'checked': checked, 'missing_ids': missing, 'changes': changes}, indent=2))
    audit = json.loads(OUT.read_text())
    titles = json.loads((ROOT/'viz/data/championship_weekend.json').read_text())['games']
    audit['championship_venue_checks'] = []
    for g in titles:
        comp = by_id[str(g['id'])]['competitions'][0]
        if not isinstance(comp.get('neutralSite'),bool) or bool(g['neutral']) != comp['neutralSite']:
            raise ValueError('Championship venue disagrees with ESPN: '+str(g['id']))
        audit['championship_venue_checks'].append({'id':g['id'],'home':g['home_team'],
            'away':g['away_team'],'neutral':g['neutral'],'venue':comp.get('venue')})
    venues = C.confirmed_venues()
    wrong = {}
    for quote in C.read_jsonl(C.QUOTES):
        fixture = venues.get(int(quote['game_id']))
        if fixture and fixture[:2] == (quote.get('home'), quote.get('away')) and fixture[2] != bool(quote.get('neutral')):
            wrong.setdefault(str(quote['game_id']), {'home':fixture[0], 'away':fixture[1],
                'correct_neutral': fixture[2], 'observations':0})['observations'] += 1
    audit['quote_flag_discrepancies'] = wrong
    baseline = ROOT / 'artifacts/venue_refresh_before'
    if baseline.exists():
        old = json.loads((baseline/'model_v4.json').read_text())
        titles = json.loads((ROOT/'viz/data/championship_weekend.json').read_text())['games']
        effects = []
        for g in titles:
            h, a, n = g['home_team'], g['away_team'], bool(g['neutral'])
            p_home = C.model_probability(old,h,a,False)
            p_neutral = C.model_probability(old,h,a,n)
            p_new = C.model_probability(model,h,a,n)
            effects.append({'conference':g['conference'],'home':h,'away':a,'neutral':n,
                'old_home_field_probability':p_home,'correct_venue_before_refresh':p_neutral,
                'correct_venue_after_refresh':p_new,'venue_change_pp':100*(p_neutral-p_home),
                'pff_change_pp':100*(p_new-p_neutral)})
        audit['championship_effects'] = effects
    audit['historical_board_discrepancies'] = [
        {'id':g['id'],'home':g['home'],'away':g['away'],'start':g['start']}
        for g in json.loads(C.ODDS.read_text()).get('weekly', [])
        if C.parse_time(g['start']) <= C.utcnow() and
        C.fixture_neutral(venues,g['id'],g['home'],g['away'],g.get('neutral')) != bool(g.get('neutral'))]
    # Recover the actual September model, rather than attributing today's ensemble to old picks.
    revision = '5e026267d3293a71ccb19558ba88ca2b1b7ca656'
    def archived(name):
        return json.loads(subprocess.check_output(['git','show',f'{revision}:viz/data/{name}'],cwd=ROOT))
    historical_model, historical_ratings = archived('model_v4.json'), archived('ratings.json')
    for effect in audit['historical_board_discrepancies']:
        board = next(g for g in json.loads(C.ODDS.read_text())['weekly'] if g['id']==effect['id'])
        pregame = C._model_at_start_of_week(historical_model,historical_ratings,board['week'])
        old_p = C.model_probability(pregame,board['home'],board['away'],False)
        new_p = C.model_probability(pregame,board['home'],board['away'],True)
        effect.update(archived_model_revision=revision, published_probability=board['modelSnapshot']['homeWinProbability'],
                      recovered_home_probability=old_p, corrected_neutral_probability=new_p,
                      probability_change_pp=100*(new_p-old_p))
        if abs(old_p-board['modelSnapshot']['homeWinProbability']) > 1e-6:
            raise ValueError('Archived model does not reproduce the historical lock')
    OUT.write_text(json.dumps(audit, indent=2))
    print(json.dumps({'checked': len(checked), 'missing': len(missing), 'changes': changes}, indent=2))


if __name__ == '__main__':
    main()
