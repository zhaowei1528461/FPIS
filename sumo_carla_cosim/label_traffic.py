"""Optional offline teacher. Run with Python on the Ollama host, outside simulation."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path


def validate(data, ids):
    if (not isinstance(data, dict) or set(data) != {'vehicle_id', 'type_id', 'reason'}
            or type(data['vehicle_id']) is not int or data['vehicle_id'] not in ids
            or type(data['type_id']) is not int or data['type_id'] not in range(4)
            or not isinstance(data['reason'], str) or not data['reason'].strip()):
        raise ValueError('Invalid teacher label or vehicle outside current candidates')
    return data


def label(scene, style, model, timeout, port=11434, *, schema_ids=None):
    ids = [v['vehicle_id'] for v in scene['vehicles']]
    if not ids:
        raise ValueError('No candidate vehicles')
    # During order tests, change only the list in the prompt, not the schema.
    if schema_ids is not None:
        if sorted(ids) != sorted(schema_ids):
            raise ValueError('Schema must contain exactly the scene vehicle IDs')
        ids = schema_ids
    schema = dict(type='object', additionalProperties=False,
                  properties=dict(vehicle_id=dict(type='integer', enum=ids),
                                  type_id=dict(type='integer', enum=[0, 1, 2, 3]),
                                  reason=dict(type='string')),
                  required=['vehicle_id', 'type_id', 'reason'])
    prompt = (
        f'你是交通仿真标注员。驾驶风格为{style}。请选出一辆符合该风格的背景车及其潜在冲突类型。'
        '0 追尾，1 侧向，2 切入，3 对向。坐标以主车为原点，x向前、y向左，'
        '速度和加速度是主车坐标系下的绝对分量，单位为米、秒和弧度。'
        '仅依据给出的测量值，不推断车道权限。只返回一个JSON对象，vehicle_id取候选车整数ID，'
        'type_id取整数，reason用中文结合相对位置和速度说明依据。'
        + json.dumps(scene, ensure_ascii=False, allow_nan=False))
    return validate(chat(prompt, schema, model, timeout, port), ids)


def chat(prompt, schema, model, timeout, port=11434):
    """One local request with no shared conversation history."""
    payload = dict(model=model, stream=False, format=schema, options=dict(temperature=0),
                   messages=[dict(role='user', content=prompt)])
    client = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        client.request('POST', '/api/chat', json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f'Ollama HTTP {response.status}: {response.read(512).decode(errors="replace")}')
        result = json.load(response)
        return json.loads(result['message']['content'])
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--style', required=True)
    parser.add_argument('--model', default='qwen2.5:3b')
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    failures = 0
    with args.scenes.open(encoding='utf8') as source, args.output.open('x', encoding='utf8') as dest:
        for index, text in enumerate(source):
            if args.limit is not None and index >= args.limit:
                break
            scene = json.loads(text)
            row = dict(scene=scene, style=args.style, model=args.model)
            try:
                row['label'] = label(scene, args.style, args.model, args.timeout)
            except (HTTPException, OSError, ValueError, KeyError, TypeError) as error:
                failures += 1
                row['error'] = str(error)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=dest, flush=True)
    if failures:
        raise SystemExit(f'{failures} unlabelled scenes. See error fields in {args.output}')


if __name__ == '__main__':
    main()
