"""Optional ID-blind, single-vehicle teacher trial. Does not train a policy."""
import argparse
from collections import Counter
from http.client import HTTPException
import json
import math
from pathlib import Path

from audit_traffic import audit
from label_traffic import chat


SCHEMA = dict(type='object', additionalProperties=False, properties=dict(
    priority=dict(type='integer', enum=[0, 1, 2, 3]),
    type_id=dict(type='integer', enum=[-1, 0, 1, 2, 3]), reason=dict(type='string')),
    required=['priority', 'type_id', 'reason'])


def evidence(scene, car):
    """Use only the two bodies' current measurements in the ego frame."""
    ego = scene['ego']
    x, y = car['x'], car['y']
    dx, dy = car['vx'] - ego['vx'], car['vy'] - ego['vy']
    side = '左' if y > .1 else '右' if y < -.1 else ''
    position = side + ('前方' if x > .1 else '后方' if x < -.1 else '侧方')
    aligned = car['cos_yaw'] > .99 and abs(y) < (ego['width'] + car['width']) / 2
    gap = max(0., abs(x) - (ego['length'] + car['length']) / 2) if aligned else None
    closing = -dx if x >= 0 else dx
    ttc = gap / closing if aligned and closing > 0 else None
    return dict(position=position, x_m=x, y_m=y, ego_vx=ego['vx'], vx=car['vx'],
                ax=car['ax'], relative_vy=round(dy, 4), closing_mps=round(closing, 4),
                heading_deg=round(math.degrees(math.atan2(car['sin_yaw'], car['cos_yaw'])), 1),
                gap_m=round(gap, 4) if aligned else None,
                ttc_s=round(ttc, 3) if ttc is not None else None)


def prompt_for(facts, style):
    gap = '不适用' if facts['gap_m'] is None else f"{facts['gap_m']} 米"
    ttc = '不适用' if facts['ttc_s'] is None else f"{facts['ttc_s']} 秒"
    return (
        f"驾驶风格为{style}。评估此时这辆背景车与主车的潜在交互优先级。"
        f"背景车在主车{facts['position']}，纵向位置{facts['x_m']}米，横向位置{facts['y_m']}米"
        f"（前和左为正），相对航向{facts['heading_deg']}度。"
        f"主车与背景车纵向速度分别为{facts['ego_vx']}和{facts['vx']}米/秒，"
        f"背景车纵向加速度{facts['ax']}米/秒²，横向相对速度{facts['relative_vy']}米/秒。"
        f"纵向闭合速度{facts['closing_mps']}米/秒（正值为接近），"
        f"同向车宽投影重叠时的纵向净距为{gap}，匀速纵向TTC为{ttc}。"
        "不得推断同车道、换道权限或未观测的意图。仅输出JSON。"
        "priority为0证据不足、1值得观察、2需要提前响应、3迫切。"
        "证据不足时type_id=-1且priority=0。其余情况type_id为0追尾、1侧向、2切入、3对向。"
        "reason用中文简述与当前风格和运动证据一致的理由。")


def validate_score(answer):
    if (not isinstance(answer, dict) or set(answer) != set(SCHEMA['required'])
            or type(answer['priority']) is not int or answer['priority'] not in range(4)
            or type(answer['type_id']) is not int or answer['type_id'] not in range(-1, 4)
            or (answer['priority'] == 0) != (answer['type_id'] == -1)
            or not isinstance(answer['reason'], str) or not answer['reason'].strip()):
        raise ValueError('Invalid single-vehicle score')
    return answer


def score_pass(row, cars, timeout, request):
    scores = []
    for car in cars:
        facts = evidence(row['scene'], car)
        prompt = prompt_for(facts, row['style'])
        answer = validate_score(request(prompt, SCHEMA, row['model'], timeout))
        scores.append(dict(vehicle_id=car['vehicle_id'], facts=facts, **answer))
    best = max((s['priority'] for s in scores), default=0)
    top = [s for s in scores if s['priority'] == best and best > 0]
    result = dict(scores=scores, top_ids=sorted(s['vehicle_id'] for s in top))
    if len(top) != 1:
        return dict(result, status='tie' if top else 'abstain')
    winner = top[0]
    choice = {k: winner[k] for k in ('vehicle_id', 'type_id', 'reason')}
    flags = audit(dict(scene=row['scene'], label=choice))['flags']
    if choice['type_id'] == 0 and winner['facts']['ttc_s'] is None:
        flags.append('no_longitudinal_evidence')
    return dict(result, choice=choice, flags=flags, status='review' if flags else 'candidate')


def evaluate(row, timeout, check_order=False, request=chat):
    cars = row['scene']['vehicles']
    ids = [c['vehicle_id'] for c in cars]
    if len(ids) != len(set(ids)) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('Expected unique nonnegative integer vehicle IDs')
    normal = score_pass(row, cars, timeout, request)
    result = dict(row, forward=normal, status=normal['status'])
    if check_order and len(cars) > 1:
        reverse = score_pass(row, reversed(cars), timeout, request)
        result['reverse'] = reverse
        a, b = normal.get('choice'), reverse.get('choice')
        if a or b:
            result['same_choice'] = bool(a and b and a['vehicle_id'] == b['vehicle_id']
                                         and a['type_id'] == b['type_id'])
            if not result['same_choice']:
                result['status'] = 'unstable'
            elif reverse['flags']:
                result['status'] = 'review'
        elif normal['top_ids'] != reverse['top_ids']:
            result['status'] = 'unstable'
    if result['status'] == 'candidate':
        result['label'] = normal['choice']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--style', default='保守且倾向主动让行')
    parser.add_argument('--model', default='qwen2.5:3b')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--check-order', action='store_true', help='Repeat all requests in reverse order')
    args = parser.parse_args()
    counts = Counter()
    with args.scenes.open(encoding='utf-8-sig') as source, args.output.open('x', encoding='utf8') as dest:
        for index, text in enumerate(source):
            if args.limit is not None and index >= args.limit:
                break
            scene = json.loads(text)
            row = dict(scene=scene, model=args.model, style=args.style)
            try:
                result = evaluate(row, args.timeout, args.check_order)
            except (OSError, HTTPException, KeyError, ValueError, TypeError) as exc:
                result = dict(row, status='error', error=str(exc))
            counts[result['status']] += 1
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=dest, flush=True)
            print('frame', scene.get('source_frame'), result['status'],
                  result.get('label', result.get('error', '')), flush=True)
    print(json.dumps(counts))
    if counts['error']:
        raise SystemExit('Incomplete scoring. See error fields in the output.')


if __name__ == '__main__':
    main()
