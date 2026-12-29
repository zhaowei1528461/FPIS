"""Review offline Qwen labels. Only --reverse calls the local Ollama service."""
import argparse
from http.client import HTTPException
import json
from pathlib import Path

from label_traffic import label, validate


def front_reference(ego, vehicles):
    """Nearest aligned front vehicle, using width overlap, not lane membership."""
    front = [v for v in vehicles if v['x'] > 0 and v['cos_yaw'] > .99
             and abs(v['y']) < (v['width'] + ego['width']) / 2]
    if not front:
        return None
    car = min(front, key=lambda v: v['x'])
    gap = max(0., car['x'] - (ego['length'] + car['length']) / 2)
    closing = ego['vx'] - car['vx']
    return dict(vehicle_id=car['vehicle_id'], gap_m=round(gap, 4),
                closing_mps=round(closing, 4),
                ttc_s=round(gap / closing, 3) if closing > 0 else None)


def audit(row):
    scene = row['scene']
    cars, ego = scene['vehicles'], scene['ego']
    ids = [v['vehicle_id'] for v in cars]
    report = dict(scene_id=scene.get('scene_id'), source_frame=scene.get('source_frame'),
                  front=front_reference(ego, cars), valid=False, flags=[])
    try:
        choice = validate(row.get('label'), ids)
    except ValueError as exc:
        return dict(report, error=row.get('error', str(exc)))
    actor, kind, reason = choice['vehicle_id'], choice['type_id'], choice['reason']
    car = cars[ids.index(actor)]
    y, vy = car['y'], car['vy'] - ego['vy']
    report.update(valid=True, first=actor == ids[0], label=choice,
                  x_m=car['x'], y_m=y, relative_vy_mps=round(vy, 4), ax_mps2=car['ax'])
    # Single-frame review heuristics. Never assign a replacement label.
    flags = report['flags']
    parallel = car['cos_yaw'] > .99
    separated = abs(y) > (ego['width'] + car['width']) / 2
    if kind == 0 and parallel and separated and abs(vy) < .1:
        flags.append('lateral_separation')
    if kind == 1 and parallel and abs(vy) < .1:
        flags.append('side_unsubstantiated')
    if kind == 2 and separated and y * vy >= 0:
        flags.append('no_inward_motion')
    if kind == 3 and parallel:
        flags.append('parallel_headings')
    if ('左侧' in reason and y <= .1) or ('右侧' in reason and y >= -.1):
        flags.append('check_left_right')
    if '突然加速' in reason and car['ax'] < 0 and parallel:
        flags.append('check_acceleration')
    if '追尾' in reason and kind != 0:
        flags.append('type_reason_mismatch')
    return report


def reverse_trial(row, timeout, request=label):
    cars = row['scene']['vehicles']
    scene = dict(row['scene'], vehicles=list(reversed(cars)))
    ids = [v['vehicle_id'] for v in cars]
    answer = request(scene, row['style'], row['model'], timeout, schema_ids=ids)
    return dict(label=answer, prompt_ids=ids[::-1], schema_ids=ids,
                same_vehicle=answer['vehicle_id'] == row['label']['vehicle_id'],
                same_type=answer['type_id'] == row['label']['type_id'],
                new_first=answer['vehicle_id'] == ids[-1])


def summarize(reports):
    valid = [r for r in reports if r['valid']]
    stats = dict(rows=len(reports), valid=len(valid), review=sum(bool(r['flags']) for r in valid),
                 first_choices=sum(r['first'] for r in valid))
    trials = [r['reverse'] for r in valid if 'reverse' in r]
    if trials:
        stats.update(compared=len(trials), same_vehicle=sum(t['same_vehicle'] for t in trials),
                     same_type=sum(t['same_type'] for t in trials),
                     first_after_reverse=sum(t['new_first'] for t in trials))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('output', type=Path, help='New JSONL report, never overwrites input')
    parser.add_argument('--reverse', action='store_true', help='Replay with reversed prompt candidates')
    parser.add_argument('--timeout', type=float, default=60.)
    args = parser.parse_args()
    reports = []
    with args.labels.open(encoding='utf-8-sig') as source, args.output.open('x', encoding='utf8') as dest:
        for text in source:
            if not text.strip():
                continue
            row = json.loads(text)
            report = audit(row)
            if args.reverse and report['valid'] and len(row['scene']['vehicles']) > 1:
                try:
                    report['reverse'] = reverse_trial(row, args.timeout)
                except (HTTPException, OSError, KeyError, TypeError, ValueError) as exc:
                    report['error'] = str(exc)
            print(json.dumps(report, ensure_ascii=False, allow_nan=False), file=dest, flush=True)
            reports.append(report)
    print(json.dumps(summarize(reports)))
    if any('error' in r for r in reports):
        raise SystemExit('Some records could not be processed. See report error fields.')


if __name__ == '__main__':
    main()
