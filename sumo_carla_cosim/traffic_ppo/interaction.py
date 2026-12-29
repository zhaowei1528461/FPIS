"""Scenario-level planning and one shared residual policy in NanhuCosimEnv."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import random

from .controller import proximity
from .events import EventQueue, merge_stations
from .history import FEATURES, HISTORY, TrafficHistory
from .residual import (CONDITION_FEATURES, SEMANTIC_FEATURES, WEAKNESSES,
                       ResidualPPO, ResidualTransition, condition)
from .scenario import InvalidScenario, ScenarioPlanner, supported_missions
from .semantic import EventObjective, planning_evidence


@dataclass(frozen=True)
class InteractionConfig:
    warmup_steps: int = 4
    max_replans: int = 1
    replan_interval: int = 100
    residual_scale: float = 1.5
    acceleration_min: float = -3.
    acceleration_max: float = 2.
    risk_weight: float = .5
    contact_bonus: float = 1.
    mission_weight: float = .05
    smooth_weight: float = .02
    reference_weight: float = 0.
    skip_invalid_plans: bool = False
    reward_mode: str = 'direction'
    style_weight: float = 0.
    weakness_weight: float = 0.
    realism_weight: float = 0.
    dynamic_events: bool = False
    failure_replan_steps: int = 10

    def __post_init__(self):
        numeric = (v for k, v in asdict(self).items()
                   if k not in ('skip_invalid_plans', 'reward_mode', 'dynamic_events'))
        if (self.reward_mode not in ('direction', 'semantic')
                or type(self.skip_invalid_plans) is not bool
                or type(self.dynamic_events) is not bool
                or type(self.failure_replan_steps) is not int or self.failure_replan_steps < 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in numeric)
                or any(type(x) is not int or x < 0 for x in
                (self.warmup_steps, self.max_replans, self.replan_interval))
                or self.replan_interval < 2
                or not self.acceleration_min < 0 < self.acceleration_max
                or self.residual_scale <= 0
                or min(self.risk_weight, self.contact_bonus, self.mission_weight,
                       self.smooth_weight, self.reference_weight, self.style_weight,
                       self.weakness_weight, self.realism_weight) < 0):
            raise ValueError('Invalid interaction parameters')

    def command(self, baseline, intensity, action):
        if not (math.isfinite(baseline) and 0 <= intensity <= 1 and -1 <= action <= 1):
            raise ValueError('Invalid natural acceleration, intensity or residual')
        requested = baseline + intensity * self.residual_scale * action
        return max(self.acceleration_min, min(self.acceleration_max, requested))


class RecentExperience:
    """Replaceable experience memory. Retain outcomes only, never replay PPO actions."""
    def __init__(self, capacity=6):
        self.recent = deque(maxlen=capacity)

    def recall(self, scene_id):
        return list(self.recent)

    def record(self, outcome):
        self.recent.append(outcome)

    def save(self):
        return list(self.recent)

    def load(self, data):
        self.recent.clear()
        self.recent.extend(data)


def build_interaction(cfg, output=None, *, deterministic=False, memory=None, reference_policy=None):
    if cfg['policy'] != 'qwen_residual':
        raise ValueError('Expected qwen_residual configuration')
    control = InteractionConfig(**cfg['interaction'])
    if control.skip_invalid_plans and (cfg['planner'].get('fallback') or cfg['planner'].get('mode') == 'offline'):
        raise ValueError('Skipping invalid plans requires Ollama with offline fallback disabled')
    planner = ScenarioPlanner(**cfg['planner'])
    semantic = control.reward_mode == 'semantic'
    if semantic and not set(planner.weaknesses).issubset(WEAKNESSES):
        raise ValueError(f'Semantic rewards require targets from {WEAKNESSES}')
    policy = ResidualPPO(**cfg['network'], **cfg['ppo'], device=cfg['device'], semantic=semantic)
    controller = InteractionController(policy, planner, control,
                                       cfg['candidates'], cfg['seed'], deterministic=deterministic,
                                       output=output, memory=memory, reference_policy=reference_policy)
    spec = dict(policy='qwen_residual/v1', features=FEATURES, history=HISTORY, network=cfg['network'],
                candidates=cfg['candidates'], conditions=CONDITION_FEATURES, action='tanh_normal_1d',
                residual_scale=control.residual_scale, bounds=(control.acceleration_min, control.acceleration_max))
    if semantic:
        spec.update(policy='qwen_residual/semantic-v1', conditions=SEMANTIC_FEATURES)
    return spec, policy, controller


class InteractionController:
    def __init__(self, policy, planner, config, candidates, seed, *, deterministic=False,
                 output=None, memory=None, reference_policy=None):
        self.policy, self.planner, self.cfg = policy, planner, config
        self.semantic = config.reward_mode == 'semantic'
        self.reward_totals = dict.fromkeys(('risk', 'contact', 'mission', 'style', 'weakness',
                                            'smooth', 'realism', 'reference'), 0.)
        self.coverage = dict(mission_steps=0, weakness_steps=0, observed_orders=0)
        self.history = TrafficHistory(candidates)
        self.seed, self.deterministic = seed, deterministic
        self.memory = memory if memory is not None else RecentExperience()
        self.reference_policy = reference_policy  # optional Onsite (frame, actor) -> acceleration in SI
        if config.reference_weight and reference_policy is None:
            raise ValueError('Nonzero reference_weight requires a reference policy')
        self.output = Path(output) if output is not None else None
        self.rows = []
        self.stage_training = None
        self.planning_stats = dict(ollama=0, offline=0, fallback=0, skipped=0, corrected=0, rejected_replies=0)

    def _write(self, filename, record):
        if self.output is not None:
            with (self.output / filename).open('a', encoding='utf8') as stream:
                stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + '\n')

    def _clear_metrics(self):
        self.active_steps = self.decisions = self.active_decisions = self.credited_contacts = 0
        self.return_ = self.peak_risk = 0.

    def begin_episode(self, train):
        """Stage 2 owns optimization across episodes. Standalone training reads row per tick."""
        self.stage_training = train
        self.deterministic = not train
        self.policy.model.train(train)
        self._clear_metrics()

    def on_scenario_reset(self, info, reference, road_map, dt, action_repeat):
        if action_repeat != 1:
            raise ValueError('Residual control requires action_repeat=1')
        self._clear_metrics()
        self.history.reset()
        self.queue = EventQueue(dynamic=self.cfg.dynamic_events)
        self.event_counts, self.idle_counts, self.activations = Counter(), Counter(), {}
        self.info, self.dt, self.station = info, dt, info['station_m']
        self.merges = merge_stations(reference, road_map)
        self.ego_route = reference
        self.objective = self.before_frame = self.last_terms = None
        self.tick = self.plan_count = 0
        self.next_plan_tick = self.cfg.warmup_steps
        self.styles, self.outcomes = {}, []
        self.plan = self.traffic = self.current = self.pending = self.previous_ax = None
        self.previous_action = 0.
        self.min_ttc = None
        self._display_plan('warmup')

    def episode_summary(self, reason):
        events = list(self.activations.values())
        metrics = {}
        for name in ('mission', 'weakness'):
            count = sum(o.get(name+'_steps', 0) for o in self.outcomes)
            metrics[name+'_steps'] = count
            metrics[name+'_coverage'] = count / self.active_steps if self.semantic and self.active_steps else None
        return dict(episode=self.info['episode'], scene_id=self.info['scene_id'], reason=reason,
                    steps=self.tick, planning_phases=self.plan_count, valid_plans=len(self.outcomes),
                    planned_events=self.event_counts['planned'], interventions=len(events),
                    active=self.active_steps, control_s=round(self.active_steps*self.dt, 4),
                    coverage=self.active_steps/max(1,self.tick), idle_steps=dict(self.idle_counts),
                    events=events, **metrics, **{k:self.event_counts[k] for k in (
                        'expired','absent','unavailable','dependency_failed','no_baseline','rejected')})

    def _account_step(self, event, active, end_reason):
        for _, reason in self.details['skipped_events']:
            self.event_counts[reason] += 1
        if end_reason in ('absent','no_baseline','rejected'):
            self.event_counts[end_reason] += 1
        if active:
            actor = event.actor
            record = self.activations.setdefault(event.number,dict(
                plan_index=self.plan_count, event_id=event.number, vehicle_id=actor.vehicle_id,
                mission=actor.mission, trigger=actor.trigger, first_step=self.tick+1, steps=0))
            record['steps'] += 1
            record['end_reason'] = end_reason
        else:
            if event is not None:
                why = end_reason
            elif self.queue.events:
                why = 'waiting'
            elif self.tick < self.cfg.warmup_steps:
                why = 'warmup'
            elif self.plan_count > self.cfg.max_replans:
                why = 'budget_exhausted'
            elif self.tick < self.next_plan_tick:
                why = 'cooldown'
            else:
                why = 'no_candidate'
            self.idle_counts[why] += 1
            self.details['idle_reason'] = why
        self.details['event_end'] = end_reason
        if self.cfg.dynamic_events and not self.queue.events and (
                self.details['skipped_events'] or end_reason in ('absent','no_baseline','rejected')):
            self._retry_earlier()

    def _retry_earlier(self):
        self.next_plan_tick = min(self.next_plan_tick, self.tick + self.cfg.failure_replan_steps)

    def _display_plan(self, source, plan=None, unavailable=()):
        """Keep the outcome of each event visible after it leaves the queue."""
        self.display_source = source
        self.display_target = plan.target_weakness if plan else None
        self.display_actors, self.display_events = [], {}
        numbers = {e.actor.vehicle_id: e.number for e in self.queue.events}
        for actor in plan.actors if plan else ():
            number = numbers.get(actor.vehicle_id)
            status = ('unavailable' if actor.vehicle_id in unavailable else
                      'queued' if actor.ppo_control else 'natural')
            item = dict(asdict(actor), event_id=number, status=status, waited=0,
                        controlled_steps=0, start_s=None, end_s=None)
            self.display_actors.append(item)
            if number is not None:
                self.display_events[number] = item

    def interaction_snapshot(self):
        result = dict(source=self.display_source, plan_index=self.plan_count, dt=self.dt,
                      target_weakness=self.display_target, actors=[dict(a) for a in self.display_actors])
        if self.cfg.dynamic_events:
            result.update(interventions=len(self.activations), coverage=self.active_steps/max(1,self.tick))
        if self.semantic and self.last_terms is not None:
            result.update(reward_terms=dict(self.last_terms), semantic=dict(self.details['semantic']))
        return result

    def _display_step(self, active):
        for item in self.display_events.values():
            if item['status'] == 'active':
                item['status'] = 'finished'
        for number, reason in self.details['skipped_events']:
            self.display_events[number]['status'] = reason
        for queued in self.queue.events:
            if queued.waited and not queued.elapsed:
                self.display_events[queued.number].update(status='waiting', waited=queued.waited)
        current = self.display_events.get(self.details['event_id'])
        if current is None:
            return
        if not self.details['event_active']:
            current.update(status='waiting', waited=self.details['waited'])
        elif not active:
            current['status'] = 'rejected'
        else:
            # Tick zero begins at t=0, regardless of SUMO's warm-start clock.
            if current['start_s'] is None:
                current['start_s'] = self.tick * self.dt
            current['controlled_steps'] += 1
            current.update(status='active', end_s=(self.tick+1) * self.dt)

    def _observe(self, frame, session):
        eligible = session.controllable_ids() if hasattr(session, 'controllable_ids') else None
        return self.history.push(frame, eligible, retain=self.queue.retained_ids())

    def _maybe_plan(self, frame, session, merge_distance):
        if (self.queue.events or self.tick < self.next_plan_tick or self.plan_count > self.cfg.max_replans
                or not self.traffic.valid[1:, -1].any()):
            return
        info = self.info
        # The course's SUMO seed is fixed. Vary the scenario independently on reruns.
        key = (self.seed, info['scene_id'], info['seed'], info['episode'], self.plan_count)
        seed = random.Random(str(key)).randrange(2**31)
        profiles = {}
        if hasattr(session, 'background_profile'):
            profiles = {int(i): session.background_profile(int(i)) for i in self.traffic.actor_ids if i >= 0}
        context = dict(dt=self.dt, frame=frame.frame, route_case=info['route_case'], stage=info['stage'],
                       simulation_seed=info['seed'], merge_distance_m=merge_distance,
                       sumo_profiles=profiles, completed_plans=self.outcomes,
                       previous_styles=dict(self.styles), recent_outcomes=self.memory.recall(info['scene_id']),
                       previous_target=self.plan.target_weakness if self.plan else None,
                       episode_peak_risk=self.peak_risk, min_ttc_s=self.min_ttc)
        if self.semantic or self.cfg.dynamic_events:
            context['interaction_evidence'] = planning_evidence(
                frame, set(self.traffic.actor_ids), self.ego_route, self.station)
        if self.cfg.dynamic_events:
            options = supported_missions(context['interaction_evidence'])
            if not options:
                return  # No request or budget consumption without an observable task.
            context['event_missions'] = options
        # Count a rejected planning phase once, never as a per-tick retry.
        self.plan_count += 1
        self.next_plan_tick = self.tick + self.cfg.replan_interval
        try:
            self.plan = self.planner.plan(self.traffic, scene_id=info['scene_id'], seed=seed, context=context)
        except Exception as exc:
            skip = self.cfg.skip_invalid_plans and isinstance(exc, InvalidScenario)
            self._write('plans.jsonl', dict(episode=info['episode'], frame=frame.frame, plan_index=self.plan_count,
                                            source='skipped' if skip else 'error',
                                            error=self.planner.last_error, request=self.planner.last_request))
            if skip:
                self._display_plan('skipped')
                if self.cfg.dynamic_events:
                    self._retry_earlier()
                self.planning_stats['skipped'] += 1
                self.planning_stats['rejected_replies'] += len(self.planner.last_request['rejected'])
                logging.warning('Skipping invalid plan at frame %s. %s', frame.frame, exc)
                return
            raise
        source = self.planner.last_source
        rejected = self.planner.last_request['rejected']
        self.planning_stats[source] += 1
        self.planning_stats['rejected_replies'] += len(rejected)
        if source == 'ollama' and rejected:
            self.planning_stats['corrected'] += 1
            logging.warning('Qwen corrected scene %s at frame %s after %s rejection(s). %s',
                            info['scene_id'], frame.frame, len(rejected), rejected[-1]['error'])
        elif source == 'fallback':
            logging.warning('Offline fallback at frame %s. %s', frame.frame, self.planner.last_error)
        unavailable = self.queue.install(self.plan, session, self.styles)
        controlled = {a.vehicle_id for a in self.plan.actors if a.ppo_control}
        self.event_counts['planned'] += len(controlled)
        self.event_counts['unavailable'] += len(controlled.intersection(unavailable))
        if self.cfg.dynamic_events and not self.queue.events:
            self._retry_earlier()
        self._display_plan(source, self.plan, unavailable)
        self.outcomes.append(dict(target_weakness=self.plan.target_weakness, active_steps=0,
                                  peak_risk=0., credited_contacts=0))
        if self.semantic:
            self.outcomes[-1].update(mission_steps=0, weakness_steps=0, observed_orders=0,
                                     mission_sum=0., weakness_sum=0.)
        self._write('plans.jsonl', dict(episode=info['episode'], frame=frame.frame, plan_index=self.plan_count,
                                        source=self.planner.last_source, error=self.planner.last_error,
                                        request=self.planner.last_request, plan=asdict(self.plan),
                                        unavailable=unavailable,
                                        events=[(e.number, e.actor.vehicle_id) for e in self.queue.events]))

    def _state(self, actor, session, previous):
        self.baseline = session.natural_acceleration(actor.vehicle_id)
        if self.baseline is None:
            return None
        return condition(self.traffic, actor.vehicle_id, actor.style, actor.mission,
                         actor.intensity, True, previous, self.baseline,
                         self.plan.target_weakness if self.semantic else None)

    def before_step(self, frame, session):
        if self.pending is not None:
            raise RuntimeError('Each command requires exactly one post-action frame')
        if self.traffic is None:
            self.traffic = self._observe(frame, session)
        self.source = self.traffic
        merge_distance = next((s - self.station for s in self.merges if s >= self.station - 4.), None)
        self._maybe_plan(frame, session, merge_distance)
        event, skipped = self.queue.select(frame, self.source.actor_ids, self.previous_ax, merge_distance)
        self.previous_ax = frame.ego.ax
        self.actor = self.slot = self.requested = self.reference = None
        self.details = dict(plan_index=self.plan_count, skipped_events=skipped,
                            merge_distance_m=merge_distance, previous_action=self.previous_action,
                            event_id=None, planned_actor=None, event_active=False, baseline=None)
        sample = (0., 0., 0., 0.)
        if self.semantic:
            self.before_frame = frame
            self.last_terms = None
            self.details.update(target_weakness=self.display_target, semantic={},
                                reward_terms=dict.fromkeys(self.reward_totals, 0.))
        if event is None and self.queue.events:
            waiting = self.queue.events[0]
            self.details.update(event_id=waiting.number, planned_actor=waiting.actor.vehicle_id,
                                trigger=waiting.actor.trigger, waited=waiting.waited)
        if event is not None:
            actor = event.actor
            if self.semantic and event.elapsed == 0:
                self.objective = EventObjective()
            if self.current is None:
                self.current = self._state(actor, session, self.previous_action)
            self.details.update(event_id=event.number, planned_actor=actor.vehicle_id, style=actor.style,
                                mission=actor.mission, trigger=actor.trigger, intensity=actor.intensity,
                                event_active=True, baseline=self.baseline)
            if self.current is not None:
                if self.current.actor_id != actor.vehicle_id:
                    raise RuntimeError('Event no longer matches the conditioned actor')
                self.slot = self.current.slot
                sample = self.policy.select(self.current, self.deterministic)
                self.decisions += 1
                self.requested = self.cfg.command(self.baseline, actor.intensity, sample[0])
                if self.reference_policy is not None:
                    self.reference = self.reference_policy(frame, actor)
                    if self.reference is not None and not math.isfinite(self.reference):
                        raise ValueError('Nonfinite Onsite reference')
                if session.command_background_acceleration(actor.vehicle_id, self.requested):
                    self.actor = actor.vehicle_id
        self.pending = frame.frame, event, self.current, sample
        return self.actor

    def _semantic_reward(self, frame, actor, station, change, deviation):
        score = self.objective.observe(actor, self.plan.target_weakness, self.before_frame,
                                       frame, self.ego_route, self.station, station, self.dt, self.baseline)
        cfg = self.cfg
        # A confirmed impact cannot earn a pass, a style match or a weakness bonus.
        valid = float(not self.contact)
        terms = dict(risk=cfg.risk_weight * self.risk * valid,
                     contact=cfg.contact_bonus * self.contact,
                     mission=cfg.mission_weight * score['mission'] * valid,
                     style=cfg.style_weight * score['style'] * valid,
                     weakness=cfg.weakness_weight * score['weakness'] * valid,
                     smooth=-cfg.smooth_weight * change**2,
                     realism=-cfg.realism_weight * max(score['unrealistic'], float(self.contact)),
                     reference=-cfg.reference_weight * deviation**2)
        self.last_terms = terms
        self.details.update(reward_terms=terms, semantic=score)
        for key, value in terms.items():
            self.reward_totals[key] += value
        outcome = self.outcomes[-1]
        for key, count in (('mission_steps', score['mission_available']),
                           ('weakness_steps', score['weakness_available']),
                           ('observed_orders', score['order'] is not None)):
            self.coverage[key] += int(count)
            outcome[key] += int(count)
        outcome['mission_sum'] += score['mission'] * valid
        outcome['weakness_sum'] += score['weakness'] * valid
        return sum(terms.values())

    def _reward(self, frame, session, actor, action, station):
        selected = next((o for o in frame.obstacles if o.id == self.actor), None)
        self.measured = selected.acceleration if selected is not None else None
        self.risk = proximity(frame.ego, selected) if selected is not None else 0.
        self.contact = bool(self.actor is not None and frame.collision
                            and session.background_contact(self.actor, frame))
        if self.actor is None:
            return 0.
        change = (action - self.previous_action) * actor.intensity
        deviation = self.requested - self.reference if self.reference is not None else 0.
        if self.semantic:
            return self._semantic_reward(frame, actor, station, change, deviation)
        # Original v1 direction penalty, kept for ablations.
        sign = 1. if actor.mission in ('pass_first', 'compete_for_gap') else -1.
        mismatch = max(0., -sign * action) * actor.intensity
        return (self.cfg.risk_weight * self.risk + self.cfg.contact_bonus * self.contact
                - self.cfg.mission_weight * mismatch - self.cfg.smooth_weight * change**2
                - self.cfg.reference_weight * deviation**2)

    def after_transition(self, frame, session, terminal, truncated, reason, metrics):
        source_frame, event, obs, sample = self.pending
        action = sample[0]
        active = self.actor is not None
        reward = self._reward(frame, session, event.actor if event else None, action, metrics['station'])
        self.before_frame = None
        self.traffic = self._observe(frame, session)
        self.current = None
        bootstrap = 0.
        end_reason = None
        if event is not None:
            event.elapsed += 1
            if (active and not terminal and event.elapsed < event.actor.duration_steps
                    and self.actor in self.traffic.actor_ids):
                self.current = self._state(event.actor, session, action)
            if self.current is not None:
                bootstrap = self.policy.value(self.current) if truncated else None
            if self.current is None or truncated:
                if active or event.elapsed > 1:
                    session.release_background(event.actor.vehicle_id)
                if not active:
                    end_reason = 'no_baseline' if obs is None else 'rejected'
                elif terminal or truncated:
                    end_reason = reason
                elif event.elapsed >= event.actor.duration_steps:
                    end_reason = 'completed'
                elif self.actor not in self.traffic.actor_ids:
                    end_reason = 'absent'
                else:
                    end_reason = 'no_baseline'
                self.queue.finish(end_reason == 'completed')
                self.previous_action = 0.
            else:
                self.previous_action = action
        self.row = ResidualTransition(obs, *sample, reward, active, bootstrap,
                                      event.number if event else -1, source_frame)
        self.pending = None
        self.details.update(bootstrap=bootstrap, latent=sample[3], reference_acceleration=self.reference)
        self.active_steps += int(active)
        self.active_decisions += int(active)
        self.credited_contacts += int(self.contact)
        self.return_ += reward
        self.peak_risk = max(self.peak_risk, self.risk)
        if active:
            outcome = self.outcomes[-1]
            outcome['active_steps'] += 1
            outcome['peak_risk'] = max(outcome['peak_risk'], self.risk)
            outcome['credited_contacts'] += int(self.contact)
        self.station = metrics['station']
        self._account_step(event, active, end_reason)
        ttc = metrics['min_ttc_s']
        if ttc is not None:
            self.min_ttc = ttc if self.min_ttc is None else min(ttc, self.min_ttc)
        self._display_step(active)
        self.tick += 1
        if self.stage_training is not None and (terminal or truncated):
            self._write('interaction_episodes.jsonl', self.episode_summary(reason))
        # A live event needs at most one inactive boundary, even for a long idle episode.
        if self.stage_training and (active or (self.rows and self.rows[-1].bootstrap is None)):
            self.rows.append(self.row)
        if self.stage_training is not None:
            self._write('interaction_steps.jsonl', dict(episode=self.info['episode'], frame=source_frame,
                        train=self.stage_training, actor_id=self.actor, active=active, action=action,
                        reward=reward, contact=self.contact, requested_acceleration=self.requested,
                        measured_acceleration=self.measured, pair_risk=self.risk, **self.details))
        if (terminal or truncated) and self.plan is not None:
            self.memory.record(dict(scene_id=self.info['scene_id'], reason=reason, peak_risk=self.peak_risk,
                                    min_ttc_s=self.min_ttc, credited_contacts=self.credited_contacts,
                                    plans=self.outcomes, active_steps=self.active_steps))
