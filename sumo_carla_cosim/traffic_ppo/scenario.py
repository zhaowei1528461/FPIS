"""Episode-level Qwen planner. Only measured, pre-action traffic enters the prompt."""
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from http.client import HTTPException
import json
import math
import random
from typing import Tuple

from .history import SCALE

if __package__ == 'traffic_ppo':  # Standalone trainer / SafeDreamer project_dir
    from label_traffic import chat
else:
    from ..label_traffic import chat


STYLES = ('aggressive', 'conservative', 'normal', 'hesitant', 'competitive', 'passive')
MISSIONS = ('pass_first', 'yield', 'compete_for_gap', 'slow_follow', 'natural_driving')
TRIGGERS = ('immediate', 'ego_approaching_merge', 'ego_entering_merge',
            'ego_start_acceleration', 'ego_braking', 'close_gap')


@dataclass(frozen=True)
class Actor:
    vehicle_id: int
    style: str
    mission: str
    trigger: str = 'immediate'
    intensity: float = 0.
    ppo_control: bool = False
    duration_steps: int = 15
    wait_steps: int = 30


@dataclass(frozen=True)
class DependentActor(Actor):
    after_vehicle_id: int = -1


@dataclass(frozen=True)
class Plan:
    scene_id: int
    seed: int
    target_weakness: str
    actors: Tuple[Actor, ...]


ACTOR_KEYS = frozenset(field.name for field in fields(Actor))


def supported_missions(evidence, *, legacy_weights=False):
    options = {}
    for vid, hints in evidence.items():
        choices = []
        if hints['crossing_ahead_m'] is not None:
            choices.extend(('pass_first', 'compete_for_gap', 'yield'))
        # The original offline sampler counted each independent reason to yield.
        if hints['following_ego'] and (legacy_weights or 'yield' not in choices):
            choices.append('yield')
        if hints['leader_gap_m'] is not None:
            choices.append('slow_follow')
        if choices:
            options[vid] = choices
    return options


def _allowed_triggers(data):
    if data['context'].get('merge_distance_m') is None:
        return [t for t in TRIGGERS if 'merge' not in t]
    return list(TRIGGERS)


class InvalidScenario(ValueError):
    """Ollama returned content, but no attempt produced a valid plan."""


def _history(obs, slot):
    """At most three earlier measured samples, expressed in the current ego frame."""
    valid = obs.valid[slot, :-1].nonzero()[0]
    if len(valid) > 3:
        valid = valid[[0, len(valid) // 2, -1]]
    return [[int(i) + 1 - obs.valid.shape[1],
             *(round(float(v), 3) for v in (obs.tracks[slot, i] * SCALE)[:6])]
            for i in valid]


def _traffic(obs):
    scene = obs.scene()
    ego = scene['ego']
    ego['history'] = _history(obs, 0)
    slots = {int(actor): i for i, actor in enumerate(obs.actor_ids, 1) if actor >= 0}
    for car in scene['vehicles']:
        slot = slots[car['vehicle_id']]
        if not obs.valid[slot, -1]:
            raise ValueError('Only currently observed vehicles can be planned')
        car['history'] = _history(obs, slot)
        x, y = car['x'], car['y']
        dx, dy = car['vx'] - ego['vx'], car['vy'] - ego['vy']
        distance = math.hypot(x, y)
        dot = x * dx + y * dy
        t = min(3., max(0., -dot / max(dx*dx + dy*dy, 1e-8)))
        car['ego_pair'] = dict(distance_m=round(distance, 2),
                               closing_mps=round(-dot / max(distance, 1e-6), 2),
                               closest_m_3s=round(math.hypot(x + t*dx, y + t*dy), 2))
    return scene


def _schema(data, capacity, duration, wait, *, use_defaults=False, keep_primary=None):
    ids = [car['vehicle_id'] for car in data['vehicles']]
    options = data['context'].get('event_missions')

    def actor(controlled):
        # Constrain the *combination* of fields during decoding. Independent enums
        # previously allowed e.g. mission="yield" together with ppo_control=false.
        properties = dict(
            vehicle_id=dict(type='integer', enum=ids),
            style=dict(type='string', enum=[s for s in STYLES if not controlled or s != 'passive']),
            mission=dict(type='string', enum=[m for m in MISSIONS if (m != 'natural_driving') == controlled]),
            trigger=dict(type='string', enum=list(TRIGGERS) if controlled else ['immediate']),
            intensity=(dict(type='number', exclusiveMinimum=0, maximum=1) if controlled
                       else dict(type='number', enum=[0])),
            ppo_control=dict(type='boolean', enum=[controlled]))
        required = list(properties)
        if controlled and not use_defaults:
            properties.update(duration_steps=dict(type='integer', minimum=1, maximum=duration),
                              wait_steps=dict(type='integer', minimum=0, maximum=wait))
        return dict(type='object', additionalProperties=False, properties=properties, required=required)

    def controlled(primary=False):
        # Group vehicles with identical admissible tasks so a small model can
        # select a consistent (vehicle, mission) pair during constrained decoding.
        groups = {}
        for vid in ids:
            if vid in options and (keep_primary is None or (vid == keep_primary) == primary):
                groups.setdefault(tuple(options[vid]), []).append(vid)
        branches = []
        for missions, vehicles in groups.items():
            branch = actor(True)
            props = branch['properties']
            props['vehicle_id']['enum'] = vehicles
            props['mission']['enum'] = list(missions)
            props['trigger']['enum'] = ['immediate'] if primary else _allowed_triggers(data)
            if not primary:
                props['after_vehicle_id'] = dict(type='integer', enum=list(options))
            branches.append(branch)
        return branches[0] if len(branches) == 1 else dict(anyOf=branches)

    # A required controlled object expresses the cross-vehicle constraint without
    # relying on the decoder supporting JSON Schema "contains" or tuple arrays.
    properties = dict(
        scene_id=dict(type='integer', enum=[data['scene_id']]),
        seed=dict(type='integer', enum=[data['seed']]),
        target_weakness=dict(type='string', enum=data['weaknesses']),
        primary_actor=actor(True))
    if options is not None:
        properties['primary_actor'] = controlled(primary=True)
        minimum = min(2, capacity, len(options))
        if minimum == 2:
            properties['secondary_actor'] = controlled()
        required = list(properties)
        if capacity > minimum and keep_primary is None:
            other = actor(False)
            if len(options) > minimum:
                other = dict(anyOf=[controlled(), other])
            properties['actors'] = dict(type='array', items=other, maxItems=capacity-minimum)
        return dict(type='object', additionalProperties=False, properties=properties, required=required)
    if capacity > 1:
        properties['actors'] = dict(type='array', items=dict(anyOf=[actor(True), actor(False)]),
                                    minItems=1, maxItems=capacity - 1)
    return dict(type='object', additionalProperties=False, properties=properties, required=list(properties))


def _prompt(data, capacity, duration, wait, correction=''):
    evidence = ''
    if 'interaction_evidence' in data['context']:
        evidence = ('interaction_evidence为当前几何估计，按车辆ID索引，不保证未来通行权。'
                    'crossing_ahead_m为主车沿路线到预估交叉点的距离。抢先、竞争优先选有交叉点的车辆，'
                    '主动让行优先选有交叉点或跟在主车后的车辆，减速跟驰优先选有前车间距leader_gap_m的车辆。'
                    'mission_steps和weakness_steps分别是可评估帧数，对应sum为这些帧的累计评分，'
                    'observed_orders是观测到的交叉顺序次数，不能当作任务成功率。')
    order = (f'actors数组只填写另外1至{capacity-1}辆车，按事件顺序排列，不得重复primary_actor的ID。'
             if capacity > 1 else '仅有一个可用名额，只填写primary_actor，省略actors。')
    options = data['context'].get('event_missions')
    if options:
        minimum = min(2, capacity, len(options))
        order = ('受控车辆只能从event_missions中选择，任务必须属于对应ID的列表。'
                 'primary_actor必须立即触发immediate。按优先级排列，独立事件可在前车等待时提前执行。'
                 '仅在确实有先后依赖时填写after_vehicle_id，限本计划更早的受控车，前置事件失败则跳过。')
        if minimum == 2:
            order += '必须再选另一辆受控车作为secondary_actor，ID不得重复。条件允许时选不同任务。'
        if capacity > minimum:
            order += f'可选actors数组只填额外的0至{capacity-minimum}辆不同车辆，不重复前面的ID。'
        else:
            order += '无需actors数组。'
    timing = (f'主动交互可省略时长。若指定，duration_steps为1至{duration}的整数，'
              f'wait_steps为0至{wait}的整数。')
    if correction:
        timing = f'上次输出未通过校验，{correction}。请重新生成完整计划，省略duration_steps和wait_steps，使用默认时长。'
    return (
        '你是多车交互场景设计员。只输出符合JSON结构的单个场景。根据历史测试结果、既往风格和'
        '本次种子的风格建议选择一个待测弱点。候选车顺序随机，按运动证据选择有交互价值的多辆车，'
        'ID不可重复。为各车分配符合相对位置、航向和间距的风格与意图，自然地形成通行次序。'
        '避免无故急停或刻意撞车。不要推断车道权限，不输出轨迹和加速度。'
        '先从候选中选出最有交互价值的一辆作为primary_actor，必须主动交互，ppo_control=true。'
        f'{order}{evidence}'
        '每次只激活一辆车。尽量安排至少两次不同风格的交互。'
        '第一个事件优先immediate。主动交互ppo_control=true，0<intensity<=1，'
        '意图限pass_first抢先、yield让行、compete_for_gap竞争间隙、slow_follow减速跟驰。'
        '其他车ppo_control=false，natural_driving，immediate，强度0。passive只能自然行驶。'
        f'{timing}'
        'ego_approaching_merge为合流前25米内，ego_entering_merge为合流点前后4米内，'
        'merge_distance_m未知时勿用。ego_start_acceleration为主车加速度上穿0.3，'
        'ego_braking为加速度不大于-0.5，close_gap为两车中心距不大于15米。'
        '坐标为当前主车前向x和左向y，速度和加速度为绝对分量，米秒弧度制。'
        'sumo_profiles按车辆ID记录期望跟车时距tau_s、随机性sigma、期望速度系数speed_factor。'
        'recent_outcomes是过往测试记录，completed_plans是本回合已结束的计划。'
        'target_weakness表示待验证假设，不能把同回合的其他车辆碰撞归因于该计划。'
        'history行是[相对步,x,y,vx,vy,ax,ay]，空表示没有更早记录。'
        'closing_mps正值为接近，closest_m_3s为相对匀速下3秒内最小中心距。\n'
        + json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(',', ':')))


class ScenarioPlanner:
    def __init__(self, *, mode='ollama', model='qwen2.5:3b', timeout=60., port=11434,
                 fallback=False, validation_retries=2, max_actors=4, duration_steps=15, wait_steps=30,
                 weaknesses=('gap_selection', 'braking_response', 'yield_decision'), request=None,
                 default_duration_steps=None):
        if default_duration_steps is None:
            default_duration_steps = duration_steps
        if (mode not in ('ollama', 'offline') or type(fallback) is not bool
                or type(validation_retries) is not int or validation_retries < 0
                or not isinstance(model, str) or not model.strip()
                or type(port) is not int or not 1 <= port <= 65535
                or type(timeout) not in (int, float) or not (0 < timeout < math.inf)
                or type(max_actors) is not int or max_actors < 1
                or type(duration_steps) is not int or duration_steps < 1
                or type(default_duration_steps) is not int or not 1 <= default_duration_steps <= duration_steps
                or type(wait_steps) is not int or wait_steps < 0
                or not isinstance(weaknesses, (tuple, list)) or not weaknesses
                or any(not isinstance(w, str) or not w.strip() for w in weaknesses)):
            raise ValueError('Invalid scenario planner configuration')
        self.mode, self.model, self.timeout, self.port = mode, model, timeout, port
        self.fallback, self.max_actors = fallback, max_actors
        self.validation_retries = validation_retries
        self.duration_steps, self.wait_steps = duration_steps, wait_steps
        self.default_duration_steps = default_duration_steps
        self.weaknesses = tuple(weaknesses)
        self.request = chat if request is None else request
        self.last_request = self.last_source = self.last_error = None

    def _validate(self, raw, data):
        ids = {car['vehicle_id'] for car in data['vehicles']}
        capacity = min(len(ids), self.max_actors)
        options = data['context'].get('event_missions')
        minimum = min(2, capacity, len(options)) if options is not None else min(2, capacity)
        # Preserve the public Plan.actors contract, including legacy plan JSON.
        # Never turn a model-selected natural driver into a controlled one.
        split = isinstance(raw, dict) and 'primary_actor' in raw
        prefix = []
        if split:
            raw = dict(raw)
            primary = raw.pop('primary_actor')
            if not isinstance(primary, dict) or primary.get('ppo_control') is not True:
                raise ValueError('primary_actor must select a controlled vehicle with ppo_control=true')
            rest = raw.get('actors', [])
            if not isinstance(rest, (list, tuple)):
                raise ValueError('actors must be an array of the remaining vehicles')
            prefix.append('primary_actor')
            leading = [primary]
            if options is not None and minimum == 2:
                if 'secondary_actor' not in raw:
                    raise ValueError('A distinct controlled secondary_actor is required')
                prefix.append('secondary_actor')
                leading.append(raw.pop('secondary_actor'))
            raw['actors'] = [*leading, *rest]
        if not isinstance(raw, dict) or set(raw) != {'scene_id', 'seed', 'target_weakness', 'actors'}:
            raise ValueError('Expected exactly scene_id, seed, target_weakness and actors')
        for key in ('scene_id', 'seed'):
            if type(raw[key]) is not int or raw[key] != data[key]:
                raise ValueError(f'{key} must equal {data[key]}')
        if raw['target_weakness'] not in self.weaknesses:
            raise ValueError(f'target_weakness must be one of {self.weaknesses}')
        if not isinstance(raw['actors'], (list, tuple)) or not minimum <= len(raw['actors']) <= capacity:
            raise ValueError(f'actors must contain {minimum}..{capacity} distinct vehicles')
        actors = []
        for index, entry in enumerate(raw['actors']):
            if not isinstance(entry, dict):
                raise ValueError(f'actors[{index}] must be an object')
            vehicle_id = entry.get('vehicle_id')
            field = prefix[index] if index < len(prefix) else f'actors[{index-len(prefix)}]'
            path = f'{field} (vehicle_id={vehicle_id!r})'
            unknown = set(entry) - ACTOR_KEYS
            dependent = options is not None and 'after_vehicle_id' in entry
            if dependent:
                unknown.remove('after_vehicle_id')
                prior = entry['after_vehicle_id']
                if (type(prior) is not int or entry.get('ppo_control') is not True or
                        not any(a.ppo_control and a.vehicle_id == prior for a in actors)):
                    raise ValueError(f'{path} after_vehicle_id must reference an earlier controlled actor')
            if unknown:
                raise ValueError(f'{path} unexpected fields {sorted(unknown)}')
            if type(vehicle_id) is not int or vehicle_id not in ids:
                raise ValueError(f'{path} unknown or duplicate vehicle_id, remaining IDs {sorted(ids)}')
            ids.remove(vehicle_id)
            for key, allowed in (('style', STYLES), ('mission', MISSIONS)):
                if entry.get(key) not in allowed:
                    raise ValueError(f'{path} {key}={entry.get(key)!r} must be one of {allowed}')
            if type(entry.get('ppo_control')) is not bool:
                raise ValueError(f'{path} ppo_control must be a boolean')
            event = dict(duration_steps=self.default_duration_steps, wait_steps=self.wait_steps)
            event.update(entry)
            actor = (DependentActor if dependent else Actor)(**event)
            if options is not None:
                if index < minimum and not actor.ppo_control:
                    raise ValueError(f'{path} first {minimum} vehicles must be controlled')
                if index == 0 and actor.trigger != 'immediate':
                    raise ValueError('primary_actor must use trigger=immediate')
                if actor.ppo_control and actor.mission not in options.get(vehicle_id, ()):
                    raise ValueError(f'{path} select a supported task from event_missions')
                if actor.trigger not in _allowed_triggers(data):
                    raise ValueError(f'{path} trigger has no known merge point')
            if actor.ppo_control != (actor.mission != 'natural_driving'):
                raise ValueError(f'{path} mission={actor.mission!r} conflicts with ppo_control={actor.ppo_control}, '
                                 'only natural_driving uses false')
            if actor.ppo_control and actor.style == 'passive':
                raise ValueError(f'{path} style=passive requires natural_driving and ppo_control=false')
            if actor.trigger not in TRIGGERS or (actor.ppo_control and 'trigger' not in entry):
                raise ValueError(f'{path} trigger={entry.get("trigger")!r} must be one of {TRIGGERS}')
            for key, low, high in (('duration_steps', 1, self.duration_steps), ('wait_steps', 0, self.wait_steps)):
                value = event[key]
                if type(value) is not int or not low <= value <= high:
                    raise ValueError(f'{path} {key}={value!r} must be an integer in [{low}, {high}]')
            if (type(actor.intensity) not in (int, float)
                    or not (0 < actor.intensity <= 1 if actor.ppo_control else actor.intensity == 0)):
                expected = 'a number in (0, 1]' if actor.ppo_control else '0 for natural_driving'
                raise ValueError(f'{path} intensity={entry.get("intensity")!r} must be {expected}')
            actors.append(actor)
        if not any(a.ppo_control for a in actors):
            raise ValueError('No controlled event in the scenario. Select a primary_actor with '
                             'ppo_control=true and a mission other than natural_driving')
        return Plan(data['scene_id'], data['seed'], raw['target_weakness'], tuple(actors))

    def _offline(self, data, rng):
        # Reproducible smoke plan. Prefer close encounters with some seed-dependent variation.
        cars = sorted(data['vehicles'], key=lambda c: c['ego_pair']['closest_m_3s'] * rng.uniform(.85, 1.15))
        roles = [('aggressive', 'pass_first'), ('conservative', 'yield'),
                 ('competitive', 'compete_for_gap'), ('hesitant', 'slow_follow')]
        rng.shuffle(roles)
        # Only the offline smoke planner uses this assignment rule. Never edit
        # a validated model response. Keep the v1 seeded sequence unchanged.
        evidence = data['context'].get('interaction_evidence')
        supported = {}
        if evidence:
            supported = data['context'].get('event_missions') or supported_missions(evidence, legacy_weights=True)
            cars.sort(key=lambda car: car['vehicle_id'] not in supported)
        actors = []
        for i, car in enumerate(cars[:self.max_actors]):
            if i < 3 and (not supported or car['vehicle_id'] in supported):
                style, mission = roles[i]
                if supported:
                    choices = supported[car['vehicle_id']]
                    if mission not in choices:
                        mission = rng.choice(choices)
                actors.append(dict(vehicle_id=car['vehicle_id'], style=style, mission=mission,
                                   trigger='immediate', intensity=round(rng.uniform(.35, .85), 2),
                                   ppo_control=True))
            else:
                actors.append(dict(vehicle_id=car['vehicle_id'], style=rng.choice(('normal', 'passive')),
                                   mission='natural_driving', ppo_control=False))
        return dict(scene_id=data['scene_id'], seed=data['seed'],
                    target_weakness=rng.choice(self.weaknesses), actors=actors)

    def _request_plan(self, data, capacity):
        """Retry invalid model content only. HTTP/service errors keep the existing failure policy."""
        rejected = self.last_request['rejected']
        keep_primary = None
        for attempt in range(self.validation_retries + 1):
            if attempt:
                # Temperature is zero. Change the instruction and constrain the optional
                # timing fields instead of repeating an identical deterministic request.
                feedback = f"第{attempt}次校验错误 {rejected[-1]['error'][:500]}"
                if keep_primary is not None:
                    feedback += f'。保留你已选的首车{keep_primary}，第二辆必须不同，省略额外actors。'
                self.last_request.update(
                    prompt=_prompt(data, capacity, self.duration_steps, self.wait_steps, feedback),
                    schema=_schema(data, capacity, self.duration_steps, self.wait_steps,
                                   use_defaults=True, keep_primary=keep_primary))
            try:
                raw = self.request(self.last_request['prompt'], self.last_request['schema'],
                                   self.model, self.timeout, self.port)
            except json.JSONDecodeError as exc:
                error, raw_json = str(exc), exc.doc
            else:
                try:
                    return self._validate(raw, data)
                except ValueError as exc:
                    # Constrained decoding cannot express ID uniqueness across
                    # fields. On a repeated ID, preserve the model's first choice.
                    if ('event_missions' in data['context'] and 'duplicate vehicle_id' in str(exc)
                            and isinstance(raw, dict) and isinstance(raw.get('primary_actor'), dict)):
                        selected = raw['primary_actor'].get('vehicle_id')
                        if type(selected) is int and selected in data['context']['event_missions']:
                            keep_primary = selected
                    # Keep the rejected JSON as text so NaN cannot break strict JSONL logging.
                    error, raw_json = str(exc), json.dumps(raw, ensure_ascii=True)
            rejected.append(dict(attempt=attempt + 1, error=error, raw_json=raw_json))
        raise InvalidScenario(f'Qwen scene_id={data["scene_id"]} seed={data["seed"]} rejected after '
                              f'{len(rejected)} attempts. {rejected[-1]["error"]}')

    def plan(self, obs, *, scene_id, seed, context):
        """One planning phase per initialization or explicit replan. No requests during control."""
        self.last_request = self.last_source = self.last_error = None
        rng = random.Random(seed)
        data = _traffic(obs)
        if not data['vehicles']:
            raise ValueError('Cannot plan without eligible traffic')
        rng.shuffle(data['vehicles'])
        data.update(scene_id=scene_id, seed=seed, context=deepcopy(context),
                    weaknesses=list(self.weaknesses), style_hint=rng.choice(STYLES[:-1]))
        if 'event_missions' in context:
            data['context']['default_duration_steps'] = self.default_duration_steps
        capacity = min(len(data['vehicles']), self.max_actors)
        schema = _schema(data, capacity, self.duration_steps, self.wait_steps)
        prompt = _prompt(data, capacity, self.duration_steps, self.wait_steps)
        self.last_request = dict(model=self.model, input=data, prompt=prompt, schema=schema, rejected=[])
        if self.mode == 'ollama':
            try:
                plan = self._request_plan(data, capacity)
                self.last_source = 'ollama'
                return plan
            except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
                self.last_error = f'{type(exc).__name__}: {exc}'
                if not self.fallback:
                    raise
        self.last_source = 'fallback' if self.last_error else 'offline'
        return self._validate(self._offline(data, rng), data)

    def sft_example(self, plan):
        """Pair the latest prompt with a reviewed Plan or JSON object, without training."""
        if not self.last_request:
            raise RuntimeError('No scenario request to annotate')
        raw = asdict(plan) if isinstance(plan, Plan) else plan
        checked = self._validate(raw, self.last_request['input'])
        result = asdict(checked)
        actors = list(result.pop('actors'))
        first = next(i for i, a in enumerate(actors) if a['ppo_control'])
        result['primary_actor'] = actors.pop(first)
        leading = [result['primary_actor']]
        if 'secondary_actor' in self.last_request['schema']['required']:
            result['secondary_actor'] = actors.pop(0)
            leading.append(result['secondary_actor'])
        if actors:
            result['actors'] = actors
        for actor in [*leading, *actors]:
            if not actor['ppo_control'] or self.last_request['rejected']:
                actor.pop('duration_steps')
                actor.pop('wait_steps')
        return dict(messages=[dict(role='user', content=self.last_request['prompt']),
                              dict(role='assistant', content=json.dumps(result, ensure_ascii=False))])
